"""
policy_router.py
-----------------
Detects whether a query names a specific HR policy.
"""

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from rapidfuzz import fuzz, process
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

FUZZY_MATCH_THRESHOLD = 75

_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def fuzzy_detect_policy(query: str, known_policies: list[str]) -> str | None:
    if not known_policies:
        return None
    match, score, _ = process.extractOne(query, known_policies, scorer=fuzz.partial_ratio)
    return match if score >= FUZZY_MATCH_THRESHOLD else None


def llm_detect_policy(query: str, known_policies: list[str]) -> str | None:
    policy_list_str = "\n".join(f"- {name}" for name in known_policies)
    system_prompt = (
        "Given a user question and a list of known HR policy names, decide "
        "whether the question refers to exactly one specific policy.\n"
        "If yes, respond with that policy's exact name from the list.\n"
        "If the question is general or unclear, respond with exactly: None\n"
        "Respond with ONLY the policy name or 'None'."
    )
    human_prompt = f"Known policies:\n{policy_list_str}\n\nQuestion: {query}"
    response = _llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
    )
    answer = response.content.strip()
    return answer if answer in known_policies else None


def detect_policy(query: str, known_policies: list[str]) -> str | None:
    return fuzzy_detect_policy(query, known_policies) or llm_detect_policy(query, known_policies)