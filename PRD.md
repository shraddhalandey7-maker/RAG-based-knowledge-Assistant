# Product Requirements Document — my-first-rag

## Overview

A local, offline-first RAG (Retrieval-Augmented Generation) pipeline that lets a user ask natural language questions about any PDF document and receive answers drawn strictly from that document's content. No general knowledge. No hallucinations. Every answer is grounded in retrievable source passages with page citations.

---

## Problem Statement

Large PDF documents — regulatory texts, academic papers, technical manuals — are difficult to query. Reading through them manually is slow, and standard search (ctrl+F) requires knowing exact keywords. LLMs can answer questions about documents, but without grounding they fabricate information. The gap is a tool that combines the language understanding of an LLM with the precision of document-only retrieval.

---

## Goals

- Accept any PDF and answer natural language questions about it
- Return answers that are strictly grounded in the document — no added general knowledge
- Reject questions that fall outside the document's scope before wasting time on retrieval
- Show the user exactly which pages and passages were used to produce the answer
- Run entirely on a local machine with no paid APIs (except Groq's free tier for LLM inference)
- Work on Windows without any internet connection after the first setup

## Non-Goals

- No web UI — this is a CLI tool
- No multi-document support in a single session
- No conversational memory — each question is answered independently
- No real-time document updates — ingest must be re-run if the document changes
- No support for scanned PDFs (requires OCR, which is out of scope)

---

## User

A solo researcher, analyst, or student who needs to query a specific PDF document repeatedly. They are comfortable running Python scripts from the terminal but do not require a GUI. The primary use case is dense, structured documents (regulatory frameworks, policy papers, technical specs) where precision matters more than breadth.

---

## User Stories

| Story | Acceptance Criteria |
|-------|-------------------|
| As a user, I want to ingest a PDF once and query it repeatedly | Ingest runs once; query can be called any number of times without re-ingesting |
| As a user, I want to ask questions in plain language | Query accepts a natural language question as a CLI argument |
| As a user, I want answers that come only from the document | LLM is blocked from adding general knowledge or elaboration |
| As a user, I want to know which pages the answer came from | Each answer displays source filename, page number, relevance score, and text excerpt |
| As a user, I want out-of-scope questions to be rejected cleanly | Questions about topics not covered by the document return a clear "not in document" message without running a full search |
| As a user, I want the tool to work offline after setup | Embeddings are generated locally; only LLM inference calls Groq |

---

## Functional Requirements

### Ingestion (`ingest.py`)

| ID | Requirement |
|----|-------------|
| F-01 | Accept a PDF file path as a CLI argument |
| F-02 | Extract text page by page with 1-indexed page numbers preserved |
| F-03 | Chunk text into ~150-word segments with 20% (30-word) overlap |
| F-04 | Embed all chunks locally using all-MiniLM-L6-v2 via ChromaDB's ONNX runtime |
| F-05 | Persist embeddings and metadata (source filename, chunk index, page number) in a local ChromaDB vector store |
| F-06 | Build a BM25Okapi keyword index from all chunk tokens and save to `bm25_data.pkl` |
| F-07 | Send the first 8 pages of the document to Groq and generate a comprehensive topic list (~75 items) saved to `topic_index.json` |
| F-08 | Clear and recreate the ChromaDB collection on every ingest run so metadata is always fresh |
| F-09 | Display progress bars for page extraction and chunk embedding |
| F-10 | Suppress all ChromaDB, ONNX, and library-level noise from terminal output |

### Query (`query.py`)

| ID | Requirement |
|----|-------------|
| F-11 | Accept a natural language question as a CLI argument |
| F-12 | Load the topic index and call Groq to determine if the question relates to any indexed topic (semantic match, not literal keyword match) |
| F-13 | If the question is out of scope, print a clear rejection message and stop — do not run retrieval |
| F-14 | Run semantic search via ChromaDB embeddings, retrieving top 15 chunks |
| F-15 | Run BM25 keyword search, retrieving top 15 chunks — query is tokenized as individual words plus adjacent bigrams (e.g. "operational_risk") to support phrase matching and reduce false positives on generic terms |
| F-16 | Merge both result sets using Reciprocal Rank Fusion (RRF) with k=60, producing a unified ranked list of top 20 candidates |
| F-17 | Display a retrieval debug table showing chunk ID, page, semantic rank, semantic distance, BM25 rank, BM25 score, and RRF score for all 20 candidates |
| F-18 | Call Groq to score each candidate chunk 0–10 for relevance to the question |
| F-19 | Drop any chunk scoring below 6/10 |
| F-20 | Use the top 5 remaining chunks as context for answer generation |
| F-21 | Generate the final answer using Groq (Llama 3.3 70B) with a positive-instruction system prompt — instructs the model to summarise what the context says, including from methods, descriptions, and examples when no formal definition exists |
| F-22 | Display the answer in a formatted panel |
| F-23 | Display source citations showing: filename, page number, relevance score, and a 120-character text excerpt |
| F-24 | If no chunks pass the rerank threshold, inform the user and suggest rephrasing |
| F-25 | Fall back to semantic-only search if `bm25_data.pkl` is missing |

---

## Non-Functional Requirements

| ID | Requirement |
|----|-------------|
| NF-01 | All embedding runs locally — no internet required for ingest after the one-time 79MB model download |
| NF-02 | No secrets hardcoded — `GROQ_API_KEY` must be stored in `.env` only |
| NF-03 | `.env` must never be committed to version control |
| NF-04 | All terminal output must use ASCII characters only — no Unicode symbols (Windows cp1252 compatibility) |
| NF-05 | Works on Windows 11 with Python in a `.venv` virtual environment |
| NF-06 | Groq API usage stays within the free tier (14,400 requests/day) |

---

## System Architecture

### Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| PDF parsing | PyPDF2 | Extract text with page numbers |
| Chunking | Custom word-based splitter | 150-word chunks, 20% overlap |
| Embedding | ChromaDB DefaultEmbeddingFunction (all-MiniLM-L6-v2 via ONNX) | Local vector embeddings |
| Vector store | ChromaDB (persistent local) | Semantic similarity search |
| Keyword index | BM25Okapi (rank_bm25) | Keyword-based retrieval |
| Result fusion | Reciprocal Rank Fusion (RRF) | Merges semantic + BM25 ranked lists |
| Reranking | Groq (Llama 3.3 70B) | Scores each candidate 0–10 for relevance |
| Topic gating | Groq (Llama 3.3 70B) | Pre-filters out-of-scope questions |
| Answer generation | Groq (Llama 3.3 70B) | Generates document-grounded answer |
| Terminal UI | Rich | Formatted output, progress bars, panels |

### Data Flow

**Ingestion:**
```
PDF file
  -> PyPDF2: extract text page by page (1-indexed)
  -> Word-based chunker: 150-word chunks, 30-word overlap
  -> ChromaDB DefaultEmbeddingFunction: embed each chunk locally
  -> ChromaDB: store chunks + metadata (source, page, chunk_index)
  -> BM25Okapi: build keyword index -> bm25_data.pkl
  -> Groq: send first 8 pages -> generate topic list -> topic_index.json
```

**Query:**
```
Question (CLI)
  -> Load topic_index.json
  -> Groq: is question in scope? -> NO: reject and stop
  -> YES: ChromaDB: semantic search -> top 15 chunks + distances
         BM25: keyword search -> top 15 chunks + scores
             (query tokenized as words + bigrams for phrase matching)
         RRF fusion: merge both lists -> top 20 candidates
  -> Print retrieval debug table: chunk ID, page, sem rank, sem dist,
     BM25 rank, BM25 score, RRF score for all 20 candidates
  -> Groq: score each candidate 0-10
  -> Filter: drop chunks scoring below 6/10
  -> Top 5 chunks -> build context with source labels
  -> Groq: generate answer (positive-instruction prompt — summarise
     what context says; use descriptions/methods if no definition exists)
  -> Display answer + source citations
```

---

## Retrieval Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Chunk size | 150 words | Dense regulatory/academic docs need small focused chunks so individual facts aren't buried in mixed content |
| Overlap | 30 words (20%) | Prevents sentence boundary splits from breaking context continuity |
| SEMANTIC_K | 15 | Wide enough to catch semantically related passages |
| BM25_K | 15 | Wide enough to catch exact keyword matches |
| RERANK_K | 20 | Top 20 from RRF fusion sent to reranker |
| MIN_RERANK_SCORE | 6/10 | Below 6 indicates low relevance; better to return nothing than mislead |
| FINAL_K | 5 | 5 chunks ~750 words of context — sufficient without exceeding quality or token limits |
| RRF_K | 60 | Standard value; penalises lower-ranked results without too sharp a drop-off |

---

## Key Design Decisions

### Two-stage topic gating
Questions are checked against a pre-generated topic index before retrieval runs. This prevents the LLM from hallucinating answers to questions the document cannot answer, and makes out-of-scope responses fast and consistent.

Trade-off: One extra Groq API call per query. The gating prompt must be semantic (not literal keyword matching) to avoid false negatives on indirect questions.

### Hybrid retrieval (semantic + BM25 + RRF)
Semantic search alone misses specific keyword matches (named regulations, exact terms, numbered items). BM25 catches these. RRF merges both result sets without requiring score normalisation.

BM25 query tokenization uses bigrams (adjacent word pairs) alongside individual word tokens. This ensures multi-word terms like "operational risk" score as a phrase unit, preventing generic terms like "risk" — which appear in every chunk of a banking document — from dominating BM25 rankings via frequency alone.

Trade-off: Slightly more complex pipeline and higher per-query latency than pure semantic search. BM25 corpus still uses single tokens; only the query uses bigrams.

### Groq for LLM inference (free tier)
Anthropic's API is paid. Groq's free tier provides 14,400 requests/day with very fast inference, sufficient for single-user local use.

Trade-off: Llama 3.3 70B is slightly less capable than Claude Sonnet for nuanced reasoning, but performs well for document-grounded RAG tasks where the answer is present in the context.

### Local embeddings only
ChromaDB's built-in all-MiniLM-L6-v2 model runs entirely offline via ONNX after the one-time 79MB download. No embedding API key required.

Trade-off: Smaller model than commercial embedding APIs, but fast, free, and private.

### Positive-instruction system prompt
The LLM system prompt uses positive instructions ("summarise what the context says") rather than negative restrictions ("do not use general knowledge"). The prompt also instructs the model to synthesise answers from measurement methods, descriptions, and examples when a formal definition is absent — which is common in regulatory documents that define processes rather than terms.

This approach was adopted after discovering that Llama 3.3 70B refused to answer "What is X?" questions when no explicit definition sentence existed, even when the context contained directly relevant measurement methods and descriptions. Negative-restriction prompts compounded this by reinforcing the model's conservative refusal behaviour.

Trade-off: Answers are still document-grounded but slightly more synthetic when the source material is descriptive rather than definitional. The model is still instructed to use only context — no outside knowledge.

---

## Current Limitations

| Limitation | Detail |
|-----------|--------|
| Topic index covers first 8 pages only | Topics from later pages may not appear in the index, causing valid questions to be incorrectly rejected |
| Word-based chunking ignores sentence boundaries | Chunks can start or end mid-sentence, slightly degrading readability of source excerpts |
| Single PDF per session | The ChromaDB collection is cleared on every ingest run — multi-document querying is not supported |
| Scanned PDFs not supported | PyPDF2 extracts text layer only; scanned images require OCR pre-processing |
| No conversational memory | Each query is independent — follow-up questions that rely on previous answers are not supported |

---

## Potential Future Improvements

| Improvement | Value |
|-------------|-------|
| Expand topic index to cover all pages | Reduces false negatives in topic gating |
| Sentence-aware chunking | Prevents mid-sentence chunk boundaries, improving source excerpt quality |
| Multi-document support | Allow querying across multiple ingested documents simultaneously |
| Interactive CLI mode | Accept multiple questions in a session without re-loading indexes |
| `.env.example` file | Make setup clearer for new users |
| `requirements.txt` | Reproducible installs without manual pip commands |

---

## Files

| File | Purpose |
|------|---------|
| `ingest.py` | Ingests a PDF into ChromaDB, builds BM25 index and topic index |
| `query.py` | Takes a question, runs hybrid retrieval, reranks, generates answer |
| `chroma_db/` | Local persistent ChromaDB vector store (auto-created on first ingest) |
| `bm25_data.pkl` | Serialised BM25 index — corpus tokens and chunk IDs |
| `topic_index.json` | JSON list of topics covered in the document, generated at ingest time |
| `.env` | Contains `GROQ_API_KEY` — never commit this file |
| `.env.example` | Template showing required environment variables |
| `.venv/` | Python virtual environment |

---

*Last updated: 2026-05-28 (testing + debugging session)*
