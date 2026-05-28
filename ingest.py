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

import PyPDF2
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.rule import Rule

load_dotenv()

console = Console()

COLLECTION_NAME = "rag_chunks"
CHUNK_WORDS = 150
OVERLAP_WORDS = int(CHUNK_WORDS * 0.20)
BATCH_SIZE = 50
BM25_DATA_PATH = "./bm25_data.pkl"
TOPIC_INDEX_PATH = "./topic_index.json"
MODEL = "llama-3.3-70b-versatile"


def extract_pages(pdf_path: str) -> list:
    """Returns list of (page_num, text) tuples. Page numbers are 1-indexed."""
    pages = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        total = len(reader.pages)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Reading {total} pages...", total=total)
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append((i, text))
                progress.advance(task)
    return pages


def make_chunks(pages: list) -> list:
    """
    Returns list of (chunk_text, page_num) tuples.
    Page number is the PDF page where the chunk starts.
    """
    words_with_pages = []
    for page_num, text in pages:
        for word in text.split():
            words_with_pages.append((word, page_num))

    chunks = []
    start = 0
    while start < len(words_with_pages):
        end = min(start + CHUNK_WORDS, len(words_with_pages))
        chunk_words = [w for w, _ in words_with_pages[start:end]]
        chunk_page = words_with_pages[start][1]
        chunk = " ".join(chunk_words).strip()
        if chunk:
            chunks.append((chunk, chunk_page))
        start += CHUNK_WORDS - OVERLAP_WORDS
    return chunks


def generate_topic_index(pages: list, pdf_name: str, groq_client: Groq):
    """
    Sends the first 8 pages of the document to Groq and generates a list of
    all major topics covered. Saves to TOPIC_INDEX_PATH.
    """
    sample_text = "\n\n".join(
        f"[Page {num}]\n{text}" for num, text in pages[:8] if text.strip()
    )

    prompt = (
        "Read the following excerpts from a document and list ALL major topics, "
        "concepts, subjects, and named items covered in this document. "
        "Be comprehensive — include every theme, term, regulation, formula, section, "
        "and named entity that appears. "
        "Return ONLY a JSON array of short strings (3–8 words each).\n\n"
        f"Document excerpts:\n{sample_text}\n\n"
        "Return only the JSON array, e.g. [\"topic one\", \"topic two\"]"
    )

    try:
        response = groq_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        start = raw.find("[")
        end = raw.rfind("]") + 1
        topics = json.loads(raw[start:end])
    except Exception as e:
        console.print(f"[yellow]Topic index generation failed: {e}. Skipping.[/yellow]")
        return

    index = {"document": pdf_name, "topics": topics}
    with open(TOPIC_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    console.print(f"Topic index saved — [cyan]{len(topics)}[/cyan] topics indexed.")


def main():
    if len(sys.argv) < 2:
        console.print("[red]Usage: python ingest.py path/to/your_file.pdf[/red]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        console.print(f"[red]File not found: {pdf_path}[/red]")
        sys.exit(1)

    console.print(Rule(f"[bold]Ingesting: {os.path.basename(pdf_path)}[/bold]"))

    # Step 1: Extract pages with page numbers
    pages = extract_pages(pdf_path)
    console.print(f"Extracted [cyan]{len(pages)}[/cyan] pages.")

    # Step 2: Chunk with page tracking
    chunks = make_chunks(pages)
    console.print(
        f"Split into [cyan]{len(chunks)}[/cyan] chunks "
        f"(~{CHUNK_WORDS} words each, {int(OVERLAP_WORDS / CHUNK_WORDS * 100)}% overlap)."
    )

    # Step 3: Set up ChromaDB — clear existing collection so metadata is fresh
    client = chromadb.PersistentClient(path="./chroma_db")
    try:
        client.delete_collection(COLLECTION_NAME)
        console.print("Cleared existing ChromaDB collection.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )

    # Step 4: Embed and store in batches, collect BM25 corpus in parallel
    bm25_corpus = []
    bm25_ids = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding & storing chunks...", total=len(chunks))
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            docs = [c for c, _ in batch]
            ids = [f"chunk_{i + j}" for j in range(len(batch))]
            metas = [
                {
                    "source": os.path.basename(pdf_path),
                    "chunk_index": i + j,
                    "page": p,
                }
                for j, (_, p) in enumerate(batch)
            ]
            collection.add(documents=docs, ids=ids, metadatas=metas)

            for j, (doc, _) in enumerate(batch):
                bm25_corpus.append(doc.lower().split())
                bm25_ids.append(f"chunk_{i + j}")

            progress.advance(task, len(batch))

    # Step 5: Build and save BM25 index
    console.print("Building BM25 index...")
    bm25 = BM25Okapi(bm25_corpus)
    with open(BM25_DATA_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": bm25_ids}, f)
    console.print(f"BM25 index saved to [cyan]{BM25_DATA_PATH}[/cyan]")

    # Step 6: Generate topic index if GROQ_API_KEY is available
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        console.print("Generating topic index...")
        groq_client = Groq(api_key=api_key)
        generate_topic_index(pages, os.path.basename(pdf_path), groq_client)
    else:
        console.print("[yellow]GROQ_API_KEY not set — skipping topic index generation.[/yellow]")

    console.print(
        f"\n[bold green]Done![/bold green] "
        f"[cyan]{len(chunks)}[/cyan] chunks stored in ChromaDB collection "
        f"[cyan]'{COLLECTION_NAME}'[/cyan] in [dim]./chroma_db/[/dim]"
    )


if __name__ == "__main__":
    main()
