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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

FUZZY_MATCH_THRESHOLD = 75

_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
_parser = StrOutputParser()

_detect_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given a user question and a list of known HR policy names, decide "
     "whether the question refers to exactly one specific policy — even "
     "if the wording is different from the policy name. Match based on "
     "MEANING, not exact words. For example, 'sick leave' or 'medical "
     "leave' should match a 'Leave Policy' if that's the closest fit; "
     "'switching teams' or 'internal transfer' should match a "
     "'Job Rotation Policy' if that's the closest fit.\n\n"
     "If the question clearly maps to exactly one policy, respond with "
     "that policy's exact name from the list.\n"
     "If it's general or doesn't map to any one policy, respond with "
     "exactly: None\n"
     "Respond with ONLY the policy name or 'None'."),
    ("human", "Known policies:\n{policy_list}\n\nQuestion: {query}"),
])
_detect_chain = _detect_prompt | _llm | _parser


def fuzzy_detect_policy(query: str, known_policies: list[str]) -> str | None:
    if not known_policies:
        return None
    match, score, _ = process.extractOne(query, known_policies, scorer=fuzz.partial_ratio)
    return match if score >= FUZZY_MATCH_THRESHOLD else None


def llm_detect_policy(query: str, known_policies: list[str]) -> str | None:
    policy_list_str = "\n".join(f"- {name}" for name in known_policies)
    answer = _detect_chain.invoke({"policy_list": policy_list_str, "query": query}).strip()
    return answer if answer in known_policies else None


def detect_policy(query: str, known_policies: list[str]) -> str | None:
    return fuzzy_detect_policy(query, known_policies) or llm_detect_policy(query, known_policies)