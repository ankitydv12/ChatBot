"""
rag_chain.py
------------
Core RAG logic. Memory (chat history) is handled here internally —
app.py just passes the history list in, nothing extra to manage.
"""

import json
import os
from math import sqrt
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models
from langchain_core.messages import SystemMessage, HumanMessage

from policy_router import detect_policy

PROJECT_DIR = Path(__file__).resolve().parent
POLICIES_DIR = PROJECT_DIR / "data" / "policies"
POLICY_INDEX_PATH = PROJECT_DIR / "policy_index.json"
QDRANT_PATH = PROJECT_DIR / "qdrant_db"
COLLECTION_NAME = "coforge_hr_policies"
HISTORY_WINDOW = 6
GLOBAL_RETRIEVAL_COUNT = 6
MMR_CANDIDATE_COUNT = 18
MMR_LAMBDA = 0.7
NOT_FOUND_RESPONSE = (
    "I couldn't find this in the available policy documents. "
    "Please check with HR for confirmation."
)

_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def get_known_policies() -> list[str]:
    """Read the policy catalogue without querying Chroma's native metadata API."""
    if POLICY_INDEX_PATH.exists():
        try:
            names = json.loads(POLICY_INDEX_PATH.read_text(encoding="utf-8"))
            if isinstance(names, list) and all(isinstance(name, str) for name in names):
                return sorted(names)
        except (json.JSONDecodeError, OSError):
            pass

    return sorted(
        path.stem.replace("_", " ").replace("-", " ").strip()
        for path in POLICIES_DIR.glob("*.pdf")
    )


def validate_configuration() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to the .env file.")
    client = QdrantClient(path=str(QDRANT_PATH))
    try:
        if not client.collection_exists(COLLECTION_NAME):
            raise RuntimeError("Vector store not found. Run 'python ingest.py' first.")
    finally:
        client.close()


def _format_history(chat_history: list[dict]) -> str:
    recent = chat_history[-HISTORY_WINDOW:]
    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in recent
    )


def reformulate_query(query: str, chat_history: list[dict]) -> str:
    if not chat_history:
        return query
    history_text = _format_history(chat_history)
    system_prompt = (
        "Rewrite the latest question as a standalone question using the "
        "chat history, if needed. Do NOT answer it. If it's already "
        "standalone, return it unchanged. Respond with ONLY the question."
    )
    human_prompt = f"Chat history:\n{history_text}\n\nLatest question: {query}"
    response = _llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
    )
    return response.content.strip()


def _cosine_similarity(first: list[float], second: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(first, second))
    first_norm = sqrt(sum(value * value for value in first))
    second_norm = sqrt(sum(value * value for value in second))
    return numerator / (first_norm * second_norm) if first_norm and second_norm else 0.0


def _point_vector(point) -> list[float]:
    """Return Qdrant's unnamed vector, supporting either client response shape."""
    vector = point.vector
    if isinstance(vector, dict):
        return next(iter(vector.values()))
    return vector


def _mmr_select(points, limit: int):
    """Keep relevant Qdrant results while reducing overlapping policy chunks."""
    if len(points) <= limit:
        return points

    selected = [points[0]]
    remaining = list(points[1:])

    while remaining and len(selected) < limit:
        def mmr_score(candidate):
            relevance = candidate.score
            redundancy = max(
                _cosine_similarity(_point_vector(candidate), _point_vector(chosen))
                for chosen in selected
            )
            return MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * redundancy

        best = max(remaining, key=mmr_score)
        selected.append(best)
        remaining.remove(best)

    return selected


def retrieve_chunks(standalone_query: str, known_policies: list[str]):
    detected_policy = detect_policy(standalone_query, known_policies)
    query_embedding = _embeddings.embed_query(standalone_query)
    limit = 4 if detected_policy else GLOBAL_RETRIEVAL_COUNT
    query_filter = None
    if detected_policy:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="policy_name",
                    match=models.MatchValue(value=detected_policy),
                )
            ]
        )
    client = QdrantClient(path=str(QDRANT_PATH))
    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            query_filter=query_filter,
            limit=limit if detected_policy else MMR_CANDIDATE_COUNT,
            with_payload=True,
            with_vectors=not detected_policy,
        )
    finally:
        client.close()
    points = response.points if detected_policy else _mmr_select(response.points, limit)
    chunks = [
        Document(
            page_content=point.payload["page_content"],
            metadata={key: value for key, value in point.payload.items() if key != "page_content"},
        )
        for point in points
    ]
    return chunks, detected_policy


def build_prompt(standalone_query: str, chunks) -> list:
    context = "\n\n---\n\n".join(
        f"[Source: {c.metadata.get('policy_name', 'Unknown')}]\n{c.page_content}"
        for c in chunks
    )
    system_prompt = (
        "You are an HR policy assistant for Coforge employees. Answer using "
        "ONLY the policy content below. Do not guess or use outside knowledge. "
        "Give a concise, direct answer when a source passage contains the "
        "answer, including any stated number, duration, eligibility, or condition. "
        "Do not use the fallback response merely because the question does not "
        "name a policy; the retrieved context may come from multiple policies.\n\n"
        "Use the fallback response only if none of the source passages provides "
        "an answer to the question. The fallback response must be exactly: "
        f'"{NOT_FOUND_RESPONSE}"\n\n'
        f"Context:\n{context}"
    )
    return [SystemMessage(content=system_prompt), HumanMessage(content=standalone_query)]


def get_answer(query: str, chat_history: list[dict]) -> tuple[str, str | None]:
    """Returns (answer_text, detected_policy_or_None)."""
    validate_configuration()
    known_policies = get_known_policies()
    standalone_query = reformulate_query(query, chat_history)
    chunks, detected_policy = retrieve_chunks(standalone_query, known_policies)
    if not chunks:
        return NOT_FOUND_RESPONSE, detected_policy
    messages = build_prompt(standalone_query, chunks)
    response = _llm.invoke(messages)
    return response.content, detected_policy
