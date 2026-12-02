# Vietnamese E-wallet Support RAG

**Vietnamese E-wallet Support RAG** answers questions in Vietnamese using public MoMo help pages. It retrieves relevant passages, can synthesize an answer with Gemini, and links citations to the original sources. Try asking about a pending bank transfer, a charge for a canceled ride, or how to open a support request.

This portfolio prototype uses a dated snapshot of public documentation. It has no access to wallets or individual transactions. It asks for clarification or abstains when the available evidence is insufficient.

## Run the demo

Use Python 3.11+ from the repository root. These commands use Windows PowerShell.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m uvicorn wallet_rag.api:app --host 127.0.0.1 --port 8000
```

Open [the demo](http://127.0.0.1:8000) or [the API documentation](http://127.0.0.1:8000/docs). The default demo runs entirely locally with BM25 and displays an extract from the highest-ranked eligible passage. On macOS or Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.

### Enable semantic retrieval

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev,semantic]'
.\.venv\Scripts\python.exe -m scripts.fetch_models --reranker
Copy-Item .env.example .env
```

Set `RAG_ENABLE_DENSE=true` and `RAG_ENABLE_RERANKER=true` in `.env` and restart the service. This enables dense search, hybrid search, and the cross-encoder. Omit `--reranker` and leave its setting `false` to download and enable only E5. The pinned model files and tokenizers take around 270 MB to download. The CPU ONNX builds were tested on Windows x64. Qdrant runs locally in process and uses cached corpus embeddings across starts.

### Enable Gemini answers

Install `.[dev,gemini]` to add generation, or `.[dev,semantic,gemini]` for the full pipeline. Copy `.env.example` if needed, set `GEMINI_API_KEY` locally, and restart. `GEMINI_MODEL` defaults to `gemini-3.1-flash-lite`. If Gemini times out, returns invalid JSON, or refers to an unseen passage, the service returns a local cited extract. The response records the mode that produced the answer. Only use example questions with the demo. The question is sent to Gemini when configured.

## How it works

```mermaid
flowchart LR
    S[Public help pages] --> C[Curated sections and chunks]
    C --> R[BM25 and E5 / Qdrant]
    Q[Vietnamese question] --> P[Scope and ambiguity checks]
    P --> R
    R --> G[Evidence check after optional reranking]
    G --> A[Gemini or local extract with citations]
```

- Ingestion validates each record and builds stable IDs from its source and section. The [source inventory](data/SOURCES.md) documents the 38 public pages and how to maintain them.
- Retrieval compares Vietnamese BM25, multilingual E5 cosine search, reciprocal rank fusion, and a multilingual cross-encoder. [E5 model](https://huggingface.co/intfloat/multilingual-e5-small) · [Cross-encoder model](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) · [Qdrant local mode](https://github.com/qdrant/qdrant-client#local-mode)
- Gemini returns structured bullet text with chunk IDs. The API validates the IDs and resolves links from the local source record. Citation validation checks provenance. The evaluation measures source selection separately from answer quality.
- `GET /api/health` returns the available modes and corpus counts. `GET /api/sources` lists source metadata. `POST /api/ask` accepts a body such as `{"question":"Chuyển khoản báo đang xử lý thì theo dõi ở đâu?","mode":"bm25"}` and returns status, cited excerpts, mode, and timings.

## Evaluation

The [evaluation report](docs/EVALUATION.md) describes the 60 labelled questions, development and test splits, scoring, reproducible commands, and measured results. It separates retrieval quality, citation agreement, answer proxies, and latency. Case-level reports let you inspect ranking failures and trace answers back to passages.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.evaluate --split test --modes bm25
```

The linked MoMo pages can change after the recorded collection date. Check the original guidance for an actual support case.
