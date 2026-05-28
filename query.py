import sys
import os
import pickle
import json
import logging
import warnings

os.environ["ANONYMIZED_TELEMETRY"] = "False"
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("onnxruntime").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from groq import Groq
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

load_dotenv()

console = Console()

COLLECTION_NAME = "rag_chunks"
SEMANTIC_K = 15       # chunks retrieved by semantic search
BM25_K = 15           # chunks retrieved by BM25 keyword search
RERANK_K = 20         # candidates sent to reranker
FINAL_K = 5           # top chunks used to generate the answer
RRF_K = 60            # RRF constant (standard value)
MIN_RERANK_SCORE = 6  # chunks scored below this (out of 10) are dropped
MODEL = "llama-3.3-70b-versatile"
BM25_DATA_PATH = "./bm25_data.pkl"
TOPIC_INDEX_PATH = "./topic_index.json"

SYSTEM_PROMPT = (
    "You are a document assistant. Answer each question by summarising what the provided context says about the topic. "
    "Use only what is written in the context — no outside knowledge. "
    "If the context describes the topic through methods, approaches, examples, formulas, or implications, "
    "summarise those as your answer — you do not need a formal definition to respond. "
    "If the context has any relevant information at all about the topic, use it. "
    "Only say 'This information is not available in the provided document.' when the context contains "
    "zero relevant information about the topic."
)


def reciprocal_rank_fusion(ranked_lists: list, k: int = RRF_K) -> dict:
    """Merges multiple ranked lists into one score dict using RRF."""
    scores = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return scores


def rerank_with_groq(client: Groq, question: str, chunks: list) -> list:
    """
    Asks Groq to score each chunk's relevance to the question (0–10).
    Returns (score, chunk) pairs sorted highest score first, filtered by MIN_RERANK_SCORE.
    Falls back to [(10, chunk)] for each chunk if the response cannot be parsed.
    """
    passages = "\n\n".join(
        f"[{i + 1}] {c['text'][:800]}"
        for i, c in enumerate(chunks)
    )

    prompt = (
        "Rate how relevant each passage is for answering the question below. "
        "Return ONLY a JSON array of integers (0–10), one per passage, in the same order.\n\n"
        f"Question: {question}\n\n"
        f"Passages:\n{passages}\n\n"
        "Return only the JSON array, e.g. [7, 3, 8, 2, 5]"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        start = raw.find("[")
        end = raw.rfind("]") + 1
        scores = json.loads(raw[start:end])
        scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        return [(s, c) for s, c in scored if s >= MIN_RERANK_SCORE]
    except Exception:
        return [(10, c) for c in chunks]


def is_topic_in_document(client: Groq, question: str, topic_index: dict) -> bool:
    """
    Asks Groq whether the question is answerable from the document based on
    its topic index. Returns True if relevant, False if out of scope.
    """
    topics_str = "\n".join(f"- {t}" for t in topic_index.get("topics", []))
    doc_name = topic_index.get("document", "the document")

    prompt = (
        f"The following topics are covered in a document called '{doc_name}':\n\n"
        f"{topics_str}\n\n"
        f"Question: {question}\n\n"
        "Does this question relate to any of the topics listed above, either directly or indirectly? "
        "Consider related concepts, sub-topics, and questions about why/how/when the listed topics occurred. "
        "Only say 'no' if the question is clearly about a completely different subject not related to any listed topic. "
        "Answer with only 'yes' or 'no'."
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        answer = response.choices[0].message.content.strip().lower()
        return answer.startswith("yes")
    except Exception:
        return True


def main():
    if len(sys.argv) < 2:
        console.print("[red]Usage: python query.py \"your question here\"[/red]")
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        console.print("[red]GROQ_API_KEY not set. Add it to your .env file.[/red]")
        sys.exit(1)

    console.print(Rule("[bold]Query[/bold]"))
    console.print(f"[cyan]{question}[/cyan]\n")

    # --- Load ChromaDB ---
    db_client = chromadb.PersistentClient(path="./chroma_db")
    collection = db_client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )
    groq_client = Groq(api_key=api_key)

    # --- Topic index check ---
    if os.path.exists(TOPIC_INDEX_PATH):
        with open(TOPIC_INDEX_PATH, "r", encoding="utf-8") as f:
            topic_index = json.load(f)
        console.print("[dim]Checking topic index...[/dim]")
        if not is_topic_in_document(groq_client, question, topic_index):
            console.print(
                Panel(
                    "This information is not available in the provided document.",
                    title="[bold red]Out of Scope[/bold red]",
                    border_style="red",
                )
            )
            return

    # --- Semantic search ---
    semantic_results = collection.query(
        query_texts=[question],
        n_results=SEMANTIC_K,
    )
    semantic_ids = semantic_results["ids"][0]
    semantic_docs = semantic_results["documents"][0]
    semantic_metas = semantic_results["metadatas"][0]
    semantic_distances = semantic_results["distances"][0]

    id_to_chunk = {
        doc_id: {"id": doc_id, "text": doc, "meta": meta}
        for doc_id, doc, meta in zip(semantic_ids, semantic_docs, semantic_metas)
    }

    # --- BM25 keyword search ---
    bm25_ids_ordered = []
    bm25_score_map = {}
    if os.path.exists(BM25_DATA_PATH):
        with open(BM25_DATA_PATH, "rb") as f:
            bm25_data = pickle.load(f)

        bm25 = bm25_data["bm25"]
        corpus_ids = bm25_data["ids"]
        words = question.lower().split()
        tokenized_query = words + [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
        scores = bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:BM25_K]
        bm25_ids_ordered = [corpus_ids[i] for i in top_indices]
        bm25_score_map = {corpus_ids[i]: scores[i] for i in top_indices}

        # Fetch BM25-only chunks not already retrieved by semantic search
        missing_ids = [id_ for id_ in bm25_ids_ordered if id_ not in id_to_chunk]
        if missing_ids:
            fetched = collection.get(ids=missing_ids)
            for doc_id, doc, meta in zip(fetched["ids"], fetched["documents"], fetched["metadatas"]):
                id_to_chunk[doc_id] = {"id": doc_id, "text": doc, "meta": meta}
    else:
        console.print(
            "[yellow]No BM25 index found — using semantic search only. "
            "Re-run ingest.py to enable hybrid search.[/yellow]\n"
        )

    # --- RRF fusion ---
    rrf_scores = reciprocal_rank_fusion([semantic_ids, bm25_ids_ordered])
    top_ids = sorted(rrf_scores, key=lambda id_: rrf_scores[id_], reverse=True)[:RERANK_K]
    candidates = [id_to_chunk[id_] for id_ in top_ids if id_ in id_to_chunk]

    # --- Retrieval debug table ---
    sem_rank_map = {doc_id: rank + 1 for rank, doc_id in enumerate(semantic_ids)}
    sem_dist_map = {doc_id: dist for doc_id, dist in zip(semantic_ids, semantic_distances)}
    bm25_rank_map = {doc_id: rank + 1 for rank, doc_id in enumerate(bm25_ids_ordered)}

    console.print("\n[bold]Retrieval Debug[/bold]")
    console.print(
        f"{'Chunk ID':<12} {'Page':<6} {'Sem Rank':<10} {'Sem Dist':<12} {'BM25 Rank':<11} {'BM25 Score':<12} {'RRF Score'}"
    )
    console.print("-" * 75)
    for doc_id in top_ids:
        chunk = id_to_chunk.get(doc_id, {})
        page = chunk.get("meta", {}).get("page", "?")
        sem_rank = str(sem_rank_map.get(doc_id, "-"))
        sem_dist = f"{sem_dist_map[doc_id]:.4f}" if doc_id in sem_dist_map else "-"
        bm25_rank = str(bm25_rank_map.get(doc_id, "-"))
        bm25_score = f"{bm25_score_map[doc_id]:.4f}" if doc_id in bm25_score_map else "-"
        rrf = f"{rrf_scores[doc_id]:.6f}"
        console.print(
            f"{doc_id:<12} {str(page):<6} {sem_rank:<10} {sem_dist:<12} {bm25_rank:<11} {bm25_score:<12} {rrf}"
        )
    console.print()

    # --- Rerank with Groq ---
    console.print(f"[dim]Reranking {len(candidates)} candidates with hybrid search (semantic + BM25 + RRF)...[/dim]\n")
    scored_chunks = rerank_with_groq(groq_client, question, candidates)
    final_scored = scored_chunks[:FINAL_K]

    if not final_scored:
        console.print("[yellow]No sufficiently relevant chunks found. Try rephrasing your question.[/yellow]")
        return

    final_chunks = [c for _, c in final_scored]

    # --- Build context ---
    context_parts = []
    for i, chunk in enumerate(final_chunks, start=1):
        meta = chunk["meta"]
        page = meta.get("page", "unknown")
        source = meta.get("source", "unknown")
        context_parts.append(f"[Source {i}: {source}, page {page}]\n{chunk['text']}")
    context = "\n\n---\n\n".join(context_parts)

    # --- Generate answer ---
    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Context:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Note: If the context describes this topic through methods, approaches, examples, or descriptions "
                "rather than a formal definition, use that information to construct your answer."
            )},
        ],
    )
    answer = response.choices[0].message.content

    # --- Display ---
    console.print(Panel(answer, title="[bold green]Answer[/bold green]", border_style="green"))
    console.print("\n[bold]Sources used:[/bold]")
    for i, (score, chunk) in enumerate(final_scored, start=1):
        meta = chunk["meta"]
        page = meta.get("page", "unknown")
        excerpt = chunk["text"][:120].replace("\n", " ").strip()
        console.print(
            f"  [cyan]{i}.[/cyan] {meta['source']} — "
            f"[bold]page {page}[/bold]  "
            f"[dim](relevance {score}/10)[/dim]\n"
            f"     [dim italic]\"{excerpt}...\"[/dim italic]"
        )


if __name__ == "__main__":
    main()
