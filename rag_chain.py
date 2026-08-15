"""
rag_chain.py
------------
Core RAG logic. Memory (chat history) is handled here internally —
app.py just passes the history list in, nothing extra to manage.
"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage

from policy_router import detect_policy

PROJECT_DIR = Path(__file__).resolve().parent
POLICIES_DIR = PROJECT_DIR / "data" / "policies"
POLICY_INDEX_PATH = PROJECT_DIR / "policy_index.json"
FAISS_PATH = PROJECT_DIR / "faiss_index"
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
    if not (FAISS_PATH / "index.faiss").exists():
        raise RuntimeError("Vector store not found. Run 'python ingest.py' first.")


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


def retrieve_chunks(standalone_query: str, known_policies: list[str]):
    detected_policy = detect_policy(standalone_query, known_policies)
    vectorstore = FAISS.load_local(
        str(FAISS_PATH), _embeddings, allow_dangerous_deserialization=True
    )
    if detected_policy:
        chunks = vectorstore.similarity_search(
            standalone_query,
            k=4,
            fetch_k=20,
            filter={"policy_name": detected_policy},
        )
    else:
        chunks = vectorstore.max_marginal_relevance_search(
            standalone_query,
            k=GLOBAL_RETRIEVAL_COUNT,
            fetch_k=MMR_CANDIDATE_COUNT,
            lambda_mult=MMR_LAMBDA,
        )
    return chunks, detected_policy


def build_prompt(standalone_query: str, chunks) -> list:
    context = "\n\n---\n\n".join(
        f"[Source: {c.metadata.get('policy_name', 'Unknown')}]\n{c.page_content}"
        for c in chunks
    )
    system_prompt = (
        "You are the Coforge India HR Policy Assistant. Be friendly, concise, "
        "and helpful. Follow these rules in order:\n"
        "1. For greetings or simple conversation, reply naturally and briefly. "
        "Do not use the fallback response.\n"
        "2. For questions about your capabilities, say that you help employees "
        "understand the available Coforge India HR-policy documents.\n"
        "3. For HR-policy questions, make factual claims ONLY from the retrieved "
        "policy context below. Never invent rules, entitlements, eligibility, "
        "dates, or exceptions.\n"
        "4. If the context is related but does not clearly answer a vague question, "
        "briefly state the limitation and ask one useful clarifying question. "
        "For example, a question about medical leave may need clarification about "
        "sick leave, hospitalisation, or another leave type.\n"
        "5. For clearly unrelated questions, politely say that you are focused on "
        "Coforge India HR-policy questions.\n"
        "6. Use the fallback only for an HR-policy question when none of the "
        "retrieved passages is relevant. The fallback response must be exactly: "
        f'"{NOT_FOUND_RESPONSE}"\n\n'
        f"Retrieved policy context:\n{context}"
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
