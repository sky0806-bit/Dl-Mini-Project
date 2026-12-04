# Professor Presentation Guide

## Project in one sentence

This project searches uploaded documents by semantic similarity: it embeds document passages and a natural-language query with the same local language model, then uses FAISS to rank the passages closest to the query and show their original source references.

## A 30-second opening

“Traditional keyword search can miss a useful passage when the question uses different words from the document. My application converts both the document passages and the user's question into vectors using Sentence Transformers. It searches those vectors with FAISS and returns ranked passages with filename, page, and chunk metadata. It performs retrieval only; it does not generate an answer or guarantee that a retrieved passage is correct.”

## What happens when a document is uploaded

1. The user selects PDF, DOCX, or TXT files in Streamlit.
2. The loader extracts text. PDF extraction preserves page numbers; DOCX and TXT are treated as one text section because they do not provide reliable page boundaries here.
3. The text is normalized for Unicode and whitespace. Empty or unreadable documents are rejected with an error.
4. Each PDF page is split into chunks of up to 500 words with 100 words of overlap. The overlap carries context across chunk boundaries. Page boundaries are kept; chunks do not cross between PDF pages.
5. The SHA-256 hash of the uploaded bytes is the document ID. If the same bytes were already indexed, ingestion skips them.
6. `all-MiniLM-L6-v2` converts every chunk into a 384-number vector. Vectors are L2-normalized and stored in a FAISS `IndexFlatIP` index. JSON stores the parallel filename, document ID, page number, chunk ID, and passage text.
7. The FAISS index and JSON metadata are saved locally, so the application can reload them on a later run.

## What happens for a search

1. The user writes a natural-language question.
2. The same model encodes it into a normalized 384-dimensional vector.
3. FAISS compares that vector with each stored passage vector. Since vectors are normalized, inner product equals cosine similarity.
4. The application sorts by score and shows up to the selected Top-K passages, along with their source metadata. The minimum-similarity control can hide weak matches; weak candidates remain available to inspect.

Cosine similarity is a ranking score, not a probability. A score of 0.046 does **not** mean a 4.6% chance that the result is correct. It means the vectors have a small cosine similarity. The screenshot's 0.046 and 0.033 candidates are weak matches. In the earlier interface, the nearest passages were shown even when all scores were weak. The updated interface uses a default 0.15 display cutoff and groups lower-scoring candidates under “low-similarity candidates.” Because the screenshot does not show its query, we cannot tell whether the results answer that specific question. Use one of the built-in demo questions to demonstrate a clearly related topic.

## Suggested 4-minute demonstration

1. Open **Overview**. Point out the indexed document and passage counts, then walk through the five displayed stages: upload, extract/chunk, embed, index, retrieve.
2. Open **Search** and click **“How can people protect themselves from phishing?”** Click **Search passages**. Show the ranked passage, cosine score, filename, page, and chunk ID. Explain that the result is a passage from the source, not a generated answer.
3. Change the minimum similarity slider. Explain that it controls display of weak matches; it does not retrain the model or change the score.
4. Open **Documents** to show the indexed source and how a document can be removed. Explain that duplicate bytes are detected by their SHA-256 document ID.
5. Open **Evaluation**. Explain Precision@K, Recall@K, MRR, and latency, then clearly state the limitation below before presenting any metric as evidence.

If the PDF has not been indexed on this machine, upload `Sample_Knowledge_Base_for_Semantic_Search.pdf` first. The sample TXT files are also available in `sample_documents/`.

## Evaluation: what to say accurately

- **Precision@K:** relevant returned items divided by K.
- **Recall@K:** relevant returned items divided by all labeled relevant items.
- **MRR:** reciprocal rank of the first relevant result, averaged across queries.
- **Average response time:** elapsed query-embedding plus retrieval time in this implementation.

The dashboard's current convenience set is generated from indexed content and labels relevance at the **document** level. It is suitable as a demonstration that the metric code executes, but it is not a rigorous, independent benchmark: its query is taken from an indexed passage, and multiple passages can come from the same document. For a defensible evaluation, prepare separate human-written queries, label the relevant sources (or passages) before searching, keep those queries out of the indexed text where practical, and report the labeling method and dataset size. Do not claim the current convenience-set values establish general search accuracy.

## Architecture to draw on the board

```text
PDF / DOCX / TXT
      |
      v
Text extraction --> cleanup --> page-aware overlapping chunks
                                     |
                                     v
Query --> same Sentence Transformer --> normalized vectors
                                     |
                                     v
                         FAISS IndexFlatIP (cosine)
                                     |
                                     v
                      ranked passages + source metadata
```

## Likely questions and short answers

**Is this ChatGPT or RAG?**  
No. It is the retrieval component often used before RAG. It finds passages; it does not call a generative model or synthesize an answer.

**Why use embeddings instead of keywords?**  
Embeddings can place paraphrases and related concepts near each other even when they do not share the same exact terms. Exact keyword search can still be useful, especially for names and identifiers; hybrid search is a future improvement.

**Why normalize vectors?**  
For unit-length vectors, the dot product equals cosine similarity. That lets FAISS inner-product search implement cosine ranking efficiently.

**Why FAISS `IndexFlatIP`?**  
It performs exact inner-product search and is simple to inspect for a college project. It scans all indexed vectors, so it is suitable for a modest local collection. Larger collections can use an approximate index or a vector database.

**What is the meaning of the score?**  
It measures vector similarity and is used to rank candidates. It is not calibrated confidence, probability, or a correctness guarantee.

**How are sources traceable?**  
Each vector's array position corresponds to a metadata record containing document hash, filename, page where available, chunk ID, and the original passage text.

**What are the limitations?**  
Scanned PDFs need OCR; DOCX page numbers are unavailable; word-based chunks can break at arbitrary boundaries; a single-document collection makes document-level evaluation uninformative; and exact flat search scales linearly with the vector count.

**What would you improve next?**  
Use a held-out human-labeled query set, add OCR and more file formats, compare embedding models, add hybrid lexical/vector retrieval, and build RAG answer generation with citations as a separate layer.

## Start the application

From PowerShell in the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

