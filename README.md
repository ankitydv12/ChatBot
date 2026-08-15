# Coforge HR Policy Assistant

A small Streamlit RAG chatbot for the Coforge India HR-policy PDFs.

## Setup

1. Create and activate a Python 3.12 virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
4. Put only India-policy PDFs in `data/policies/`.
5. Build the local Qdrant vector database: `python ingest.py`
6. Run the UI: `streamlit run app.py`

## Test without Streamlit

Run `python clitest.py` and ask questions such as:

- `What does the Notice Period Policy say about resignation?`
- `What are the leave rules?`

The first question is searched only in the Notice Period Policy. The second is searched across all indexed policies.

## Design

- `ingest.py` extracts PDF text, chunks it, embeds it, and rebuilds a local Qdrant collection.
- `policy_router.py` detects an explicitly named policy.
- `rag_chain.py` retrieves policy chunks and produces a grounded answer.
- `app.py` provides the Streamlit chat UI.

Answers are instructed to use only retrieved policy content. Employees should confirm final decisions with HR.
