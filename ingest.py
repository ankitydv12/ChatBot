"""
ingest.py
---------
Loads policy PDFs, strips boilerplate pages, chunks, embeds, and
persists to a local Chroma vector store.

Run:
    python ingest.py
"""

import json
import re
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

PROJECT_DIR = Path(__file__).resolve().parent
POLICIES_DIR = PROJECT_DIR / "data" / "policies"
POLICY_INDEX_PATH = PROJECT_DIR / "policy_index.json"
VECTOR_STORE_PATH = PROJECT_DIR / "vector_store.json"
CHUNK_SIZE = 1050
CHUNK_OVERLAP = 180

BOILERPLATE_PATTERNS = [
    r"table of contents",
    r"version change history",
    r"about coforge",
]
COVER_PAGE_WORD_THRESHOLD = 25


def is_boilerplate_page(text: str, page_index: int) -> bool:
    lowered = text.lower()
    for pattern in BOILERPLATE_PATTERNS:
        if re.search(pattern, lowered):
            return True
    if page_index <= 1 and len(text.split()) < COVER_PAGE_WORD_THRESHOLD:
        return True
    return False


def policy_name_from_filename(filepath: Path) -> str:
    return filepath.stem.replace("_", " ").replace("-", " ").strip()


def load_and_filter_policy(filepath: Path):
    loader = PyMuPDFLoader(str(filepath))
    pages = loader.load()
    policy_name = policy_name_from_filename(filepath)
    kept_pages = []
    for i, page in enumerate(pages):
        if is_boilerplate_page(page.page_content, i):
            continue
        page.metadata["policy_name"] = policy_name
        page.metadata["source_file"] = filepath.name
        kept_pages.append(page)
    return kept_pages, len(pages), len(kept_pages)


def build_vectorstore():
    if not POLICIES_DIR.exists():
        raise FileNotFoundError(f"'{POLICIES_DIR}' not found. Add PDFs there first.")

    pdf_files = sorted(POLICIES_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in '{POLICIES_DIR}'.")

    all_docs = []
    print(f"Found {len(pdf_files)} policy PDF(s).\n")

    for filepath in pdf_files:
        kept_pages, total, kept = load_and_filter_policy(filepath)
        print(f"  {filepath.name}: {total} pages -> {kept} kept")
        all_docs.extend(kept_pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"\nTotal chunks: {len(chunks)}")

    print("Embedding and persisting vectors locally...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    records = [
        {
            "page_content": chunk.page_content,
            "metadata": chunk.metadata,
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]
    temp_path = VECTOR_STORE_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(records), encoding="utf-8")
    temp_path.replace(VECTOR_STORE_PATH)
    print(f"Done. Vector store persisted at '{VECTOR_STORE_PATH}'.")

    policy_names = sorted({doc.metadata["policy_name"] for doc in chunks})
    POLICY_INDEX_PATH.write_text(json.dumps(policy_names, indent=2), encoding="utf-8")
    print("\nKnown policies indexed:")
    for name in policy_names:
        print(f"  - {name}")

    return records


if __name__ == "__main__":
    build_vectorstore()
