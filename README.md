# RAG for internal use

A local RAG (Retrieval-Augmented Generation) pipeline that lets you ask natural language questions about any PDF and get answers drawn strictly from that document — with page citations.

No web UI. No paid embedding APIs. Runs entirely on your machine.

---

## What it does

1. You point it at a PDF. It reads the document, chunks it, embeds every chunk locally, builds a keyword index, and generates a topic list. This happens once.
2. You ask a question. It checks whether your question is actually covered in the document. If not, it tells you immediately. If yes, it searches using both semantic similarity and keyword matching, reranks the results, and generates an answer using only what the document says.
3. Every answer includes source citations — which file, which page, how relevant the passage was, and a short excerpt.

---

## Requirements

- Python 3.10 or later
- A [Groq API key](https://console.groq.com) — free account, no credit card required
- Windows 10/11 (tested on Windows 11)

---

## Setup

**1. Clone or download this project.**

**2. Create and activate a virtual environment:**

```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install dependencies:**

```
pip install chromadb PyPDF2 rank-bm25 groq python-dotenv rich
```

On first run, ChromaDB will download the embedding model (~79 MB). This is a one-time download.

**4. Create a `.env` file in the project root:**

```
GROQ_API_KEY=your_groq_api_key_here
```

Never commit this file. It is excluded from version control via `.gitignore`.

---

## Usage

### Step 1 — Ingest a PDF

```
.venv\Scripts\python.exe ingest.py "C:/path/to/your/document.pdf"
```

This will:
- Read and chunk the PDF into ~150-word segments
- Embed every chunk locally and store in ChromaDB
- Build a BM25 keyword index (`bm25_data.pkl`)
- Send the first 8 pages to Groq and generate a topic index (`topic_index.json`)

You only need to do this once per document. If you switch to a different PDF, run ingest again — it will replace the previous document.

### Step 2 — Ask a question

```
.venv\Scripts\python.exe query.py "your question here"
```

Example:

```
.venv\Scripts\python.exe query.py "What were the two triggers that led to Basel II?"
```

The pipeline will:
1. Check if your question relates to anything covered in the document
2. Run hybrid search (semantic + keyword) across all chunks
3. Print a retrieval debug table showing how each candidate chunk ranked in semantic search, BM25, and RRF
4. Rerank the top candidates
5. Generate an answer using only what the document says
6. Show you the sources used (page numbers, relevance scores, text excerpts)

---

## Output example

```
------------- Query --------------
What were the two triggers that led to Basel II?

Retrieval Debug
Chunk ID     Page   Sem Rank   Sem Dist     BM25 Rank   BM25 Score   RRF Score
---------------------------------------------------------------------------
chunk_36     12     1          1.1203       2           4.1820       0.031778
chunk_34     11     2          1.2287       5           3.3752       0.030835
chunk_35     12     3          1.3001       4           3.7836       0.030550
...

Reranking 20 candidates with hybrid search (semantic + BM25 + RRF)...

+----------- Answer ---------------+
| The two triggers were: (1) the   |
| growth of off-balance-sheet      |
| activities not captured by the   |
| 1988 Accord, and (2)...          |
+----------------------------------+

Sources used:
  1. Basel Norms_PDF.pdf -- page 12  (relevance 9/10)
     "The transition to Basel II was driven by two key developments..."
  2. Basel Norms_PDF.pdf -- page 11  (relevance 7/10)
     "The 1988 Basel Accord did not account for..."
```

The debug table shows how every candidate chunk ranked in each search method and how those ranks were combined. Lower semantic distance = better match. Higher BM25 score = stronger keyword match. Higher RRF score = better combined rank.

---

## Out-of-scope questions

If you ask about something not covered in the document, the pipeline stops before running any search:

```
+------- Out of Scope ----------+
| This information is not       |
| available in the provided     |
| document.                     |
+-------------------------------+
```

---

## Configuration

All retrieval parameters are at the top of `query.py`. You can adjust them if needed:

| Parameter | Default | What it controls |
|-----------|---------|-----------------|
| `SEMANTIC_K` | 15 | How many chunks semantic search returns |
| `BM25_K` | 15 | How many chunks keyword search returns |
| `RERANK_K` | 20 | How many candidates are sent to the reranker |
| `MIN_RERANK_SCORE` | 6 | Minimum relevance score (0-10) to keep a chunk |
| `FINAL_K` | 5 | How many chunks are used to generate the answer |

Chunking parameters are at the top of `ingest.py`:

| Parameter | Default | What it controls |
|-----------|---------|-----------------|
| `CHUNK_WORDS` | 150 | Target word count per chunk |
| `OVERLAP_WORDS` | 30 (auto) | Words shared between adjacent chunks |

If you change chunking parameters, re-run `ingest.py` to rebuild the indexes.

---

## File structure

```
my-first-rag/
  ingest.py          <- Run once to process a PDF
  query.py           <- Run to ask questions
  .env               <- Your Groq API key (never commit)
  .env.example       <- Template for .env setup
  bm25_data.pkl      <- Keyword index (created by ingest.py)
  topic_index.json   <- Document topic list (created by ingest.py)
  chroma_db/         <- Vector store (created by ingest.py)
  .venv/             <- Python virtual environment
```

---

## Known limitations

- **Topic index covers only the first 8 pages.** Questions about topics that only appear later in the document may be incorrectly rejected as out of scope.
- **Scanned PDFs are not supported.** The tool reads the text layer of a PDF. Image-based scans need OCR pre-processing before ingestion.
- **One document at a time.** Every ingest run replaces the previous document. Multi-document querying is not currently supported.
- **No conversation memory.** Each question is answered independently. Follow-up questions that reference a previous answer won't work.

---

## Tech stack

| Tool | Purpose |
|------|---------|
| PyPDF2 | PDF text extraction |
| ChromaDB | Local vector store + ONNX embedding model (all-MiniLM-L6-v2) |
| rank-bm25 | BM25 keyword index |
| Groq (Llama 3.3 70B) | Topic gating, reranking, answer generation |
| python-dotenv | Environment variable loading |
| Rich | Terminal formatting |
