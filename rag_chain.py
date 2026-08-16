"""
rag_chain.py
------------
Core RAG logic using a local FAISS vector store, with an intent
classification step so greetings/general questions don't get forced
through the strict policy-only pipeline.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage

from policy_router import detect_policy

PROJECT_DIR = Path(__file__).resolve().parent
FAISS_INDEX_PATH = PROJECT_DIR / "faiss_index"
HISTORY_WINDOW = 6
FILTERED_K = 4
GLOBAL_K = 6
GLOBAL_FETCH_K = 15
NOT_FOUND_RESPONSE = (
    "I couldn't find this in the available policy documents. "
    "Please check with HR for confirmation."
)

_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
_vectorstore = None


def _load_vectorstore() -> FAISS:
    
    global _vectorstore
    if _vectorstore is None:
        if not FAISS_INDEX_PATH.exists():
            raise RuntimeError("Vector store not found. Run 'python ingest.py' first.")
        _vectorstore = FAISS.load_local(
            str(FAISS_INDEX_PATH), _embeddings, allow_dangerous_deserialization=True
        )
    return _vectorstore


def validate_configuration() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to the .env file.")
    _load_vectorstore()


def get_known_policies() -> list[str]:
    vectorstore = _load_vectorstore()
    names = {
        doc.metadata["policy_name"]
        for doc in vectorstore.docstore._dict.values()
        if "policy_name" in doc.metadata
    }
    return sorted(names)


def _format_history(chat_history: list[dict]) -> str:
    recent = chat_history[-HISTORY_WINDOW:]
    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in recent
    )


# ---------------------------------------------------------------------------
# Intent classification — decides whether retrieval is even needed
# ---------------------------------------------------------------------------

def classify_intent(query: str) -> str:
    """
    Returns one of: 'GREETING', 'GENERAL', 'POLICY'.
      GREETING - hi/hello/thanks/bye/small talk
      GENERAL  - about Coforge broadly, or general knowledge, not a
                 specific HR policy lookup
      POLICY   - a question that needs answering from HR policy documents
    """
    system_prompt = (
        "Classify the user's message into exactly one category:\n"
        "GREETING - greetings, thanks, small talk (e.g. 'hi', 'thank you', 'bye')\n"
        "GENERAL - general questions about Coforge as a company, or general "
        "knowledge questions unrelated to specific HR policy content\n"
        "POLICY - a question that should be answered using Coforge HR policy "
        "documents (leave, rotation, benefits, eligibility, process, etc.)\n\n"
        "Respond with ONLY one word: GREETING, GENERAL, or POLICY."
    )
    response = _llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=query)]
    )
    answer = response.content.strip().upper()
    return answer if answer in ("GREETING", "GENERAL", "POLICY") else "POLICY"


def answer_directly(query: str, chat_history: list[dict], intent: str) -> str:
    """Handles GREETING and GENERAL — no retrieval, normal assistant behavior."""
    history_text = _format_history(chat_history) if chat_history else ""

    if intent == "GREETING":
        system_prompt = (
            "You are a friendly HR assistant for Coforge employees. Respond "
            "naturally and warmly to greetings or small talk, like a helpful "
            "assistant would. Keep it brief."
        )
    else:  # GENERAL
        system_prompt = (
            "You are a helpful assistant for Coforge employees. Answer general "
            "questions naturally using your own knowledge. If the question is "
            "actually about a specific HR policy detail (leave days, eligibility, "
            "process steps), say you'd need it phrased as a policy question so "
            "you can check the official documents, rather than guessing."
        )

    messages = [SystemMessage(content=system_prompt)]
    if history_text:
        messages.append(HumanMessage(content=f"Recent conversation:\n{history_text}"))
    messages.append(HumanMessage(content=query))

    response = _llm.invoke(messages)
    return response.content


# ---------------------------------------------------------------------------
# Reformulation + retrieval (unchanged logic, used only for POLICY intent)
# ---------------------------------------------------------------------------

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
    print(chat_history)
    response = _llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
    )
    return response.content.strip()


def retrieve_chunks(standalone_query: str, known_policies: list[str]):
    vectorstore = _load_vectorstore()
    detected_policy = detect_policy(standalone_query, known_policies)

    if detected_policy:
        print(f"Detected specific policy: {detected_policy}; using filtered search.")
        chunks = vectorstore.similarity_search(
            standalone_query, k=FILTERED_K, filter={"policy_name": detected_policy}
        )
    else:
        print("No specific policy detected; using max marginal relevance search.")
        chunks = vectorstore.max_marginal_relevance_search(
            standalone_query, k=GLOBAL_K, fetch_k=GLOBAL_FETCH_K
        )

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


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def get_answer(query: str, chat_history: list[dict]) -> tuple[str, str | None]:
    """Returns (answer_text, detected_policy_or_None)."""
    validate_configuration()

    intent = classify_intent(query)

    if intent in ("GREETING", "GENERAL"):
        return answer_directly(query, chat_history, intent), None

    known_policies = get_known_policies()
    standalone_query = reformulate_query(query, chat_history)
    print("Standalone_query : ",standalone_query)
    chunks, detected_policy = retrieve_chunks(standalone_query, known_policies)
    if not chunks:
        return NOT_FOUND_RESPONSE, detected_policy
    messages = build_prompt(standalone_query, chunks)
    response = _llm.invoke(messages)
    return response.content, detected_policy