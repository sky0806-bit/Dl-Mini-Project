# Intelligent Semantic Search Engine Using Embeddings

A locally executable document search application for PDF, DOCX, and TXT files. It extracts document text, creates overlapping passages, embeds each passage with `all-MiniLM-L6-v2`, and ranks passages using cosine similarity through a FAISS inner-product index.

## Problem and objectives

Keyword search can miss useful passages when a question uses different wording from the source. This project demonstrates semantic retrieval: encode both the source passages and the natural-language query in the same vector space, then rank passages by vector similarity. The application supports source traceability, a persistent local index, and label-based retrieval evaluation.

## Architecture and methodology

```text
PDF / DOCX / TXT → extraction → whitespace cleanup → overlapping word chunks
       → Sentence Transformers embeddings → normalized vectors → FAISS IndexFlatIP
Query → same embedding model → FAISS top-K → ranked passage + source metadata
```

`src/document_loader.py` extracts text and page numbers where PDF pages provide them. `src/preprocessing.py` cleans whitespace and creates configurable chunks (default 500 words, 100 word overlap). `src/embeddings.py` batches encoding and returns normalized float32 vectors. `src/vector_store.py` pairs a FAISS index with JSON metadata and persists both under `storage/`. `src/semantic_search.py` connects ingestion and retrieval; `src/evaluation.py` implements the metrics. `app.py` provides dashboard, upload, search, evaluation, and project information sections.

Sentence embeddings map semantically related text to nearby points in a numerical vector space. L2-normalized vectors have unit length, so their dot product equals cosine similarity. FAISS `IndexFlatIP` performs exact inner-product ranking; no GPU or external API is required. Scores are ranking signals, not correctness probabilities.

## Evaluation metrics

Evaluation requires explicit relevant-document labels. Precision@K is the number of relevant returned documents divided by K; Recall@K is the number of relevant returned documents divided by the number labeled relevant. MRR is the average reciprocal rank of the first relevant result. Average response time is measured around query embedding and retrieval. The UI's convenience sample uses actual indexed passages as queries and their actual source IDs as labels; for a defensible evaluation, add representative held-out queries with manually reviewed labels. `data/evaluation/sample_queries.json` illustrates the expected format; its filenames should be replaced with IDs from indexed documents before use in a custom evaluation.

## Installation on Windows

Use Python 3.11 (64-bit) and PowerShell in this project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first application run downloads the model into the local Hugging Face cache and therefore needs internet access. Subsequent runs use the local cached model. The application stores its index and metadata in `storage/faiss_index/` and `storage/metadata/`; uploaded document bytes are not retained by the application.

Run checks with:

```powershell
pytest -v
```

## Project structure

```text
app.py                     Streamlit app
config/settings.py         Paths and defaults
src/                       Extraction, preprocessing, embeddings, FAISS, search, evaluation
tests/                     Unit tests; model behavior is mocked
sample_documents/          Small TXT examples for a demo
data/evaluation/            Example evaluation labels
storage/                    Local persistent index and metadata (created at runtime)
requirements.txt
```

## Demonstration

1. Start the app and upload both files from `sample_documents/` in Document Management.
2. Search “How do computers learn without explicit programming?” and inspect the source filename, passage, score, and chunk reference.
3. Search “What turns wind into electricity?” and observe retrieval from the renewable energy document.
4. Open Search Evaluation to run the labeled in-index sample and explain Precision@K, Recall@K, MRR, and latency. Discuss why a real evaluation should use held-out, human-labeled queries.

## Screenshots

Add screenshots of the Home, Document Management, Semantic Search, and Search Evaluation views after running the app.

## Limitations and future scope

Scanned PDFs need OCR, which is not included. DOCX has no reliable page boundaries in this extractor. The default word chunking can split at arbitrary boundaries. Flat FAISS search is exact but linear in the number of vectors. Evaluation scores are only meaningful when ground-truth labels represent real user queries. Future extensions include RAG answers, document chat, Excel/PowerPoint extraction, hybrid search, model comparisons, and user collections.
