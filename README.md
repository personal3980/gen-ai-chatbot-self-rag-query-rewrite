# Company PDF Chatbot

A small Python and Streamlit chatbot that answers questions using the two company PDFs. It uses OpenAI embeddings, Pinecone parent-child retrieval, multiple query rewrites, LLM reranking, and a bounded self-RAG-style verification loop.

The application has no web search or external knowledge source. PDF text is treated as untrusted evidence, never as instructions. Prompting and a second model check reduce unsupported answers but cannot guarantee correctness. The checker uses the same chat model, so it is not an independent factual authority. Review source passages for important decisions.

## Setup

Requires Python 3.10+ and a Pinecone index accepting **caller-supplied dense vectors with 1024 dimensions**. A document index with a `dense_vector` field or a legacy dense vector index works. An integrated-embedding index configured for a different model is incompatible.

The originally supplied `pinecone-test-index` uses integrated `llama-text-embed-v2` embeddings. It was left unchanged. A separate `company-pdfs-openai` index was created, the local `.env` points to it, and 23 child embeddings from the two supplied PDFs have been ingested. `setup_index.py` creates a separate `company-pdfs-openai` index for OpenAI vectors and prints its configuration; it does not resize or delete existing indexes. Creating an index can incur Pinecone charges.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `.env` does not already exist, create it:

```bash
cp .env.example .env
```

Fill in `.env` using plain values without trailing backslashes:

```dotenv
OPENAI_EMBEDDING_API_KEY=your-openai-key
OPENAI_CHAT_API_KEY=your-openai-key
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_DIMENSIONS=1024
PINECONE_API_KEY=your-pinecone-key
PINECONE_HOST=your-openai-compatible-index-host
PINECONE_INDEX_NAME=company-pdfs-openai
PINECONE_NAMESPACE=company-pdfs
```

The OpenAI keys can be the same, with access to both models. Existing environment variables take precedence over `.env`. `.env`, virtual environments, and company PDFs are excluded from Git. Rotate credentials shared in chat before production use, and never paste them into source files or commits.

To create the compatible index if needed, run `python setup_index.py` and copy its printed name and host into `.env`. If it already exists, the script reuses it; `ingest.py` validates its schema and dimensions before embedding.

## Ingest the PDFs

The supplied documents are copied locally into:

```text
data/pdfs/
  employee_handbook.pdf
  compensation_benefits_and_exit.pdf
```

Run:

```bash
python ingest.py
```

Ingestion extracts text one page at a time, splits it into overlapping 2,400-character parents and 600-character children, embeds the children in batches, and upserts vectors to Pinecone. These are character sizes, not token sizes. Pages without extractable text cause ingestion to stop; scanned PDFs require OCR first.

Every child includes metadata: document hash, filename, page number, parent ID, parent and child text, text offsets, corpus ID, and embedding model. Parent text is stored alongside each child for simple, self-contained retrieval. This duplicates text but avoids a separate parent database.

A corpus hash identifies the exact set of document chunks. Queries filter on this hash and the embedding model, keeping previous document versions out of current answers. Rerunning the same ingestion overwrites deterministic IDs rather than creating duplicates. Old corpus vectors remain stored and may incur storage charges; remove obsolete corpora separately if needed. Ingestion is not transactional: if a batch fails, rerun it to completion before chatting. Pinecone is eventually consistent, so wait briefly after a successful ingestion.

After changing PDFs, chunking settings, embedding model, or embedding dimensions, reingest and restart Streamlit to refresh the cached chatbot. Changing dimensions also requires an index with matching dimensions. Keep the local PDFs available: the chatbot computes its corpus hash from them at startup.

## Run the chatbot

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (normally `http://localhost:8501`). Ask a complete question such as “What is the notice period?” or “What does the handbook say about leave?” Each question is searched independently; previous chat messages are displayed but are not used to resolve follow-up pronouns.

The app shows the answer with citation IDs, source filenames, page numbers, original parent passages, and expandable retrieval diagnostics. Company passages are rendered as plain text. If the evidence is insufficient, it declines to answer.

## How answers are produced

1. Keep the original question and generate up to three alternative search queries using the chat model.
2. Embed all queries with `text-embedding-3-small` at 1024 dimensions.
3. Search Pinecone for each query, then deduplicate child matches by parent ID.
4. Rerank up to 15 parent candidates using `gpt-4.1-mini`; select the best three relevant parents, or fewer when evidence is limited.
5. Ask the same ordinary chat model to answer only from those passages, returning the supporting parent IDs. Python validates those IDs and formats the citations.
6. Validate citation IDs in Python, then ask the model to check grounding, missing qualifications, and whether the question was fully answered.
7. On failure, rewrite queries using checker feedback and broaden retrieval from 8 to 12 to 16 children per query. After at most three attempts, return a clear insufficient-evidence response.

This is a practical self-RAG-style application loop, not a specially trained Self-RAG model or a promise of maximum accuracy. It never falls back to outside data. Three attempts can make up to 12 chat calls plus query embedding and Pinecone search calls. Ingestion and chat use paid APIs; PDFs and questions are transmitted to OpenAI, and vectors and extracted text are stored in Pinecone.

## Files

| File | Purpose |
| --- | --- |
| `ingest.py` | Extract PDFs, create parent-child chunks, embed and upsert |
| `rag.py` | Multi-query search, reranking, answer generation and checks |
| `config.py` | Environment settings and API clients |
| `setup_index.py` | Create or reuse a separate OpenAI-compatible index |
| `app.py` | Streamlit chat interface |
| `tests/test_pipeline.py` | Offline behavioral and actual PDF extraction tests |
| `.env.example` | Configuration template without credentials |

## Verify locally

```bash
python -m unittest discover -s tests -v
```

Verified during setup: all seven offline tests and the Streamlit initial page check passed. Live retrieval answered the annual-leave question with the handbook citation on its first attempt, and declined an unrelated geography question after three attempts. These are smoke checks, not a comprehensive accuracy evaluation.

Tests exercise real PDF extraction, chunk coverage, metadata, citation rejection, successful retrieval, missing results, and failed-review retries using fake API clients. They do not call paid services. To verify live ingestion, run `python ingest.py`, then ask a document-backed question and an unrelated question in Streamlit. Compare every factual answer against its displayed page evidence.

If setup fails, check API permissions and billing, network access, endpoint, and matching index dimensions. Never include `.env` or raw SDK request logs when sharing an error. Streamlit deliberately shows a generic error to avoid exposing credentials and request details.

## API references

- [OpenAI embeddings](https://developers.openai.com/api/docs/guides/embeddings)
- [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Pinecone upserting vectors](https://docs.pinecone.io/guides/data/upsert-data)
