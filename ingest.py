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
from qdrant_client import QdrantClient, models

PROJECT_DIR = Path(__file__).resolve().parent
POLICIES_DIR = PROJECT_DIR / "data" / "policies"
POLICY_INDEX_PATH = PROJECT_DIR / "policy_index.json"
VECTOR_STORE_PATH = PROJECT_DIR / "vector_store.json"
QDRANT_PATH = PROJECT_DIR / "qdrant_db"
COLLECTION_NAME = "coforge_hr_policies"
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

    print("Embedding and storing vectors in local Qdrant...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    client = QdrantClient(path=str(QDRANT_PATH))
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE
        ),
    )
    points = [
        models.PointStruct(
            id=index,
            vector=vector,
            payload={"page_content": chunk.page_content, **chunk.metadata},
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    batch_size = 64
    for start in range(0, len(points), batch_size):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start : start + batch_size],
            wait=True,
        )
    print(f"Done. Qdrant collection persisted at '{QDRANT_PATH}'.")

    policy_names = sorted({doc.metadata["policy_name"] for doc in chunks})
    POLICY_INDEX_PATH.write_text(json.dumps(policy_names, indent=2), encoding="utf-8")
    print("\nKnown policies indexed:")
    for name in policy_names:
        print(f"  - {name}")

    return client


if __name__ == "__main__":
    build_vectorstore()
