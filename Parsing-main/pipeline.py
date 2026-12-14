"""
INGESTION PIPELINE (Parse -> Chunk -> Store)
---------------------------------------------
Runs the full ingestion pipeline end-to-end for a single PDF:

    input/*.pdf
        -> parse.py        -> output/documents/<pdf>_<hash>/parsed/sample_doc.pkl
        -> chunking.py     -> output/documents/<pdf>_<hash>/chunks/chunked_data.pkl
        -> store_qdrant.py -> Qdrant collection (named after the PDF)

Each PDF has its own output/documents/<pdf>_<hash>/ folder, so processing one
PDF never overwrites another PDF's results.

Each stage still writes its own intermediate pickle to disk (not just
passed in-memory) — this keeps every stage independently re-runnable /
debuggable, same as when you ran them as three separate scripts.

Querying/answering is NOT part of this pipeline — that's an ongoing,
separate step handled by generate.py, which lets you interactively pick
which ingested collection to ask questions against.

Usage:
    python pipeline.py                      # picks a PDF from ./input/
    python pipeline.py "input/My Book.pdf"  # specific PDF

Parsing is batched (PARSE_BATCH_SIZE pages, default 20) and every batch is
checkpointed, so re-running the same command after a crash resumes.
"""

from dotenv import load_dotenv

import time
from pathlib import Path
from typing import Callable, Optional

from parse import run_parsing, find_input_pdf, get_document_dir
from chunking import run_chunking
from store_qdrant import run_storage
from tracing import span, flush

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# (stage, fraction_of_stage_done, message) -> None ; stage in {"parse","chunk","store"}
ProgressCallback = Callable[[str, float, str], None]


def run_pipeline(pdf_path=None, progress_callback: Optional[ProgressCallback] = None) -> str:
    """Parse -> chunk -> embed/store one PDF. Traced in LangSmith as one
    'ingest_pdf' run with parsing / chunking / embedding_and_storage inside."""
    pdf_path = Path(pdf_path) if pdf_path else find_input_pdf()
    doc_dir = get_document_dir(pdf_path)
    parsed_pkl = doc_dir / "parsed" / "sample_doc.pkl"
    chunks_pkl = doc_dir / "chunks" / "chunked_data.pkl"
    print(f"Output folder for this PDF: '{doc_dir}'")

    def stage_cb(stage: str):
        if not progress_callback:
            return None
        return lambda done, total, msg: progress_callback(stage, done / max(total, 1), msg)

    timings = {}
    try:
        with span("ingest_pdf", inputs={
            "pdf": pdf_path.name,
            "size_mb": round(pdf_path.stat().st_size / 1e6, 2),
            "document_id": doc_dir.name,
        }) as root:
            print("=" * 90)
            print("STAGE 1/3: PARSING (batched; re-run to resume if interrupted)")
            print("=" * 90)
            t = time.perf_counter()
            document = run_parsing(pdf_path=pdf_path, doc_dir=doc_dir, progress_callback=stage_cb("parse"))
            timings["parsing_s"] = round(time.perf_counter() - t, 1)

            print("\n" + "=" * 90)
            print("STAGE 2/3: CHUNKING")
            print("=" * 90)
            if progress_callback:
                progress_callback("chunk", 0.0, "Chunking document...")
            t = time.perf_counter()
            chunk_data = run_chunking(input_pkl=parsed_pkl, output_pkl=chunks_pkl)
            timings["chunking_s"] = round(time.perf_counter() - t, 1)
            if progress_callback:
                progress_callback("chunk", 1.0, "Chunking done.")

            print("\n" + "=" * 90)
            print("STAGE 3/3: EMBEDDING + STORING IN QDRANT")
            print("=" * 90)
            t = time.perf_counter()
            collection_name = run_storage(input_pkl=chunks_pkl, progress_callback=stage_cb("store"))
            timings["embedding_and_storage_s"] = round(time.perf_counter() - t, 1)

            root.set(collection=collection_name, pages=len(document.pages),
                     chunks=len(chunk_data["documents"]), stage_seconds=timings,
                     output_dir=str(doc_dir))
    finally:
        flush()  # make sure every span reaches LangSmith (no runs stuck "running")

    print("\n" + "=" * 90)
    print("PIPELINE COMPLETE")
    print("=" * 90)
    print(f"Your document is ready to query in Qdrant collection: '{collection_name}'")
    print("Run 'python generate.py' to ask questions about it.")

    return collection_name


if __name__ == "__main__":
    import sys
    # Optional: python pipeline.py "input/My Big Book.pdf"
    run_pipeline(sys.argv[1] if len(sys.argv) > 1 else None)
