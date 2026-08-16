"""
rag_chain.py
------------
Core RAG logic using a local FAISS vector store, with a history-aware
intent classification step that keeps the assistant scoped to:
greetings, Coforge company info, and HR policy Q&A. Anything outside
that scope gets a fixed decline response — no LLM improvisation.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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
OFF_TOPIC_RESPONSE = (
    "I'm the Coforge HR Policy Assistant, so I can only help with "
    "greetings, general questions about Coforge, and HR policy questions. "
    "I'm not able to help with that — is there anything HR-related I can "
    "help you with instead?"
)

_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
_parser = StrOutputParser()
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
# Chain 1: Intent classification — history-aware, four categories
# ---------------------------------------------------------------------------

_intent_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Classify the user's LATEST message into exactly one category. Use the "
     "recent conversation to understand follow-ups (e.g. 'in 2 months' after "
     "a leave question is still POLICY, 'yes' after being asked to rephrase "
     "is still about the same prior topic).\n\n"
     "GREETING - greetings, thanks, small talk (e.g. 'hi', 'thank you', 'bye')\n"
     "GENERAL - questions specifically about Coforge as a company (what it "
     "does, industries served, general company facts)\n"
     "POLICY - a question that should be answered using Coforge HR policy "
     "documents (leave, rotation, benefits, eligibility, process, etc.), "
     "including follow-ups to a prior policy question\n"
     "OFF_TOPIC - anything else: general knowledge, math, current events, "
     "other companies, weather, history unrelated to Coforge, coding help, "
     "or any topic not about Coforge or its HR policies\n\n"
     "Respond with ONLY one word: GREETING, GENERAL, POLICY, or OFF_TOPIC."),
    ("human", "Recent conversation:\n{history}\n\nLatest message: {query}"),
])
_intent_chain = _intent_prompt | _llm | _parser


def classify_intent(query: str, chat_history: list[dict]) -> str:
    """Returns one of: 'GREETING', 'GENERAL', 'POLICY', 'OFF_TOPIC'."""
    history_text = _format_history(chat_history) if chat_history else "(none)"
    answer = _intent_chain.invoke({"history": history_text, "query": query}).strip().upper()
    return answer if answer in ("GREETING", "GENERAL", "POLICY", "OFF_TOPIC") else "POLICY"


# ---------------------------------------------------------------------------
# Chain 2: Direct answers for GREETING / GENERAL — no retrieval involved
# ---------------------------------------------------------------------------

_greeting_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a friendly HR assistant for Coforge employees. Respond "
     "naturally and warmly to greetings or small talk, like a helpful "
     "assistant would. Keep it brief. Do not answer anything outside "
     "greetings/small talk here."),
    ("human", "{history_block}{query}"),
])
_greeting_chain = _greeting_prompt | _llm | _parser

_general_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an assistant for Coforge employees. Answer ONLY using general "
     "knowledge about Coforge the company (what it does, industries it "
     "serves, its general business focus). Keep answers brief (2-4 "
     "sentences). Do not answer questions about anything else — no math, "
     "no current events, no other companies, no general trivia, no coding "
     "help, nothing unrelated to Coforge. If asked about a specific HR "
     "policy detail, say you'd need it phrased as a policy question."),
    ("human", "{history_block}{query}"),
])
_general_chain = _general_prompt | _llm | _parser


def answer_directly(query: str, chat_history: list[dict], intent: str) -> str:
    """Handles GREETING and GENERAL — no retrieval, tightly scoped."""
    history_text = _format_history(chat_history) if chat_history else ""
    history_block = f"Recent conversation:\n{history_text}\n\n" if history_text else ""

    chain = _greeting_chain if intent == "GREETING" else _general_chain
    return chain.invoke({"history_block": history_block, "query": query})


# ---------------------------------------------------------------------------
# Chain 3: Query reformulation — used only for POLICY intent
# ---------------------------------------------------------------------------

_reformulate_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the latest question as a standalone question using the "
     "chat history, if needed. Do NOT answer it. If it's already "
     "standalone, return it unchanged. Respond with ONLY the question."),
    ("human", "Chat history:\n{history}\n\nLatest question: {query}"),
])
_reformulate_chain = _reformulate_prompt | _llm | _parser


def reformulate_query(query: str, chat_history: list[dict]) -> str:
    if not chat_history:
        return query
    history_text = _format_history(chat_history)
    return _reformulate_chain.invoke({"history": history_text, "query": query}).strip()


# ---------------------------------------------------------------------------
# Retrieval (unchanged logic, used only for POLICY intent)
# ---------------------------------------------------------------------------

def retrieve_chunks(standalone_query: str, known_policies: list[str]):
    vectorstore = _load_vectorstore()
    detected_policy = detect_policy(standalone_query, known_policies)

    if detected_policy:
        print(f"Detected policy: {detected_policy}")
        chunks = vectorstore.similarity_search(
            standalone_query, k=FILTERED_K, filter={"policy_name": detected_policy}
        )
        print(len(chunks), "chunks retrieved for policy", detected_policy)
        print(chunks[0].page_content)
    else:
        print("No specific policy detected; using global retrieval.")
        chunks = vectorstore.max_marginal_relevance_search(
            standalone_query, k=GLOBAL_K, fetch_k=GLOBAL_FETCH_K
        )

    return chunks, detected_policy


# ---------------------------------------------------------------------------
# Chain 4: Final answer generation, grounded in retrieved context
# ---------------------------------------------------------------------------

_answer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an HR policy assistant for Coforge employees. Answer using "
     "ONLY the policy content below. Do not guess, estimate, or use outside "
     "knowledge — every number or fact in your answer must come directly "
     "from the context. Give a concise, direct answer when a source passage "
     "contains the answer, including any stated number, duration, "
     "eligibility, or condition. Do not use the fallback response merely "
     "because the question does not name a policy ; the retrieved context "
     "may come from multiple policies, if only policy name is in query five the summary from context \n\n"
     "Use the fallback response only if none of the source passages "
     "provides an answer to the question. The fallback response must be "
     f'exactly: "{NOT_FOUND_RESPONSE}"\n\n'
     "Context:\n{context}"),
    ("human", "{query}"),
])
_answer_chain = _answer_prompt | _llm | _parser


def build_context(chunks) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {c.metadata.get('policy_name', 'Unknown')}]\n{c.page_content}"
        for c in chunks
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def get_answer(query: str, chat_history: list[dict]) -> tuple[str, str | None]:
    """Returns (answer_text, detected_policy_or_None)."""
    validate_configuration()

    intent = classify_intent(query, chat_history)

    if intent == "OFF_TOPIC":
        return OFF_TOPIC_RESPONSE, None

    if intent in ("GREETING", "GENERAL"):
        return answer_directly(query, chat_history, intent), None

    known_policies = get_known_policies()
    standalone_query = reformulate_query(query, chat_history)
    chunks, detected_policy = retrieve_chunks(standalone_query, known_policies)
    
    if not chunks:
        
        return NOT_FOUND_RESPONSE, detected_policy

    context = build_context(chunks)
    print("context length:", len(context))
    print(context)
    print("standalone query:", standalone_query)

    answer = _answer_chain.invoke({"context": context, "query": standalone_query})
    
    return answer, detected_policy