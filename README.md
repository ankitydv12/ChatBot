# Coforge HR Policy Assistant

A small Streamlit RAG chatbot for the Coforge India HR-policy PDFs.

## Setup

1. Create and activate a Python 3.12 virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
4. Put only India-policy PDFs in `data/policies/`.
5. Build the local FAISS index: `python ingest.py`
6. Run the UI: `streamlit run app.py`

## Test without Streamlit

Run `python clitest.py` and ask questions such as:

- `What does the Notice Period Policy say about resignation?`
- `What are the leave rules?`

The first question is searched only in the Notice Period Policy. The second is searched across all indexed policies.

## Design

- `ingest.py` extracts PDF text, chunks it, embeds it, and rebuilds a local FAISS index.
- `policy_router.py` detects an explicitly named policy.
- `rag_chain.py` retrieves policy chunks and produces a grounded answer.
- `app.py` provides the Streamlit chat UI.

Answers are instructed to use only retrieved policy content. Employees should confirm final decisions with HR.

## Technology stack

- **Python 3.12** for the application.
- **Streamlit** for the chat interface.
- **LangChain** for prompts, document processing, and retrieval orchestration.
- **OpenAI**: `text-embedding-3-small` creates embeddings and `gpt-4o-mini` handles classification, routing, query reformulation, and responses.
- **PyMuPDF** extracts text from policy PDFs.
- **FAISS** stores the local vector index for semantic similarity search.
- **RapidFuzz** performs a fast fuzzy match against known policy names before LLM-based policy routing.

## Features

- **PDF policy ingestion:** removes boilerplate/cover pages, splits remaining text into overlapping chunks, adds policy metadata, embeds chunks, and saves a local FAISS index.
- **Intent classification:** uses the current message and recent chat history to classify each request as `GREETING`, `GENERAL`, `POLICY`, or `OFF_TOPIC`.
- **Scoped responses:** greetings and Coforge company questions receive direct responses; off-topic requests receive a fixed decline response.
- **History-aware policy questions:** follow-up questions are reformulated into standalone questions before retrieval.
- **Policy routing:** when a single policy is identified, retrieval is filtered to that policy.
- **Similarity search:** explicitly routed policy questions use FAISS similarity search (`k=4`) over the matched policy's chunks.
- **MMR search:** general policy questions use FAISS Maximal Marginal Relevance (MMR) retrieval (`k=6`, `fetch_k=15`) to return relevant but less repetitive context from across policies.
- **Grounded RAG answers:** the final answer is generated only from retrieved policy chunks, with a safe fallback when no source passage answers the question.

## Code flow

### Index-building flow

`data/policies/*.pdf` → `ingest.py` → PyMuPDF text extraction → boilerplate filtering → overlapping text chunks → OpenAI embeddings → local `faiss_index/`

### Question-answering flow

`app.py` receives the user message and prior chat history, then calls `rag_chain.get_answer()`:

1. The FAISS index and OpenAI configuration are validated.
2. The LLM classifies the intent using the latest message plus up to six recent messages.
3. `OFF_TOPIC` returns the fixed scope message; `GREETING` and `GENERAL` use direct response chains without retrieval.
4. For `POLICY` questions, the question is reformulated with chat history when necessary.
5. `policy_router.py` tries RapidFuzz matching, then LLM matching, to identify a single named policy.
6. A matched policy uses filtered FAISS similarity search; otherwise FAISS MMR retrieves diverse chunks across all policies.
7. Retrieved chunks are formatted as source-labelled context and passed to the final answer prompt.
8. The answer, plus the detected policy when applicable, is returned to the Streamlit UI.
