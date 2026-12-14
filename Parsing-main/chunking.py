"""
STEP 2: CHUNKING
-----------------
Takes the parsed docling document (<doc folder>/parsed/sample_doc.pkl, produced
by parse.py) and splits it into small, meaningful chunks using docling's
HybridChunker.

Input  : output/documents/<pdf>_<hash>/parsed/sample_doc.pkl   (docling Document object)
Output : output/documents/<pdf>_<hash>/chunks/chunked_data.pkl (dict with "documents" and "metadatas")

The tokenizer used to size chunks matches the tokenizer of the model
actually used to embed chunks in store_qdrant.py / query.py (bge-m3),
so chunk sizes respect the real embedding model's token limit.

Usage:
    python chunking.py
    (or import run_chunking() from pipeline.py)
"""

import pickle
from pathlib import Path

from dotenv import load_dotenv
from collections import Counter

from tracing import span, preview

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Paths
# -----------------------------
# Per-PDF folders: output/documents/<pdf>_<hash>/{parsed,chunks}/ (see parse.py).
# pipeline.py / the app pass explicit paths; when run standalone, the most
# recently parsed PDF's folder is used.
DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "output" / "documents"


def latest_document_dir() -> Path:
    candidates = sorted(DOCUMENTS_DIR.glob("*/parsed/sample_doc.pkl"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No parsed documents in '{DOCUMENTS_DIR}'. Run parse.py first.")
    return candidates[0].parent.parent

# IMPORTANT: this must be the SAME model used for embedding in store_qdrant.py
# and query.py, so chunk sizes line up with what the embedding model expects.
EMBED_MODEL_ID = "BAAI/bge-m3"
MAX_TOKENS = 512


def build_chunker() -> HybridChunker:
    """Sets up the HybridChunker with the embedding model's own tokenizer."""
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID),
        max_tokens=MAX_TOKENS,
    )

    return HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,        # merge small neighboring chunks together
        merge_list_items=True,   # keep bullet-point lists together in one chunk
    )


def slim_metadata(chunk):
    """Extract only the useful metadata fields we need for filtering later."""
    meta = chunk.meta
    pages = sorted({
        prov.page_no
        for item in meta.doc_items
        for prov in item.prov
    })
    labels = sorted({item.label.value for item in meta.doc_items})

    return {
        "headings": meta.headings or [],
        "pages": pages,
        "labels": labels,
        "filename": meta.origin.filename,
    }


def run_chunking(input_pkl: Path = None, output_pkl: Path = None):
    """Runs chunking on a parsed docling Document and saves the result.

    Parameters
    ----------
    input_pkl : Path, optional
        Path to sample_doc.pkl produced by parse.py.
    output_pkl : Path, optional
        Where chunked_data.pkl is written.

    Returns
    -------
    dict with "documents" (list[str]) and "metadatas" (list[dict]).
    """
    if input_pkl is None:
        input_pkl = latest_document_dir() / "parsed" / "sample_doc.pkl"
    input_pkl = Path(input_pkl)
    # Default: the same PDF's folder, <doc>/chunks/chunked_data.pkl
    output_pkl = Path(output_pkl) if output_pkl else input_pkl.parent.parent / "chunks" / "chunked_data.pkl"
    output_pkl.parent.mkdir(parents=True, exist_ok=True)

    if not input_pkl.exists():
        raise FileNotFoundError(
            f"'{input_pkl}' not found. Run parse.py first (or pass its output path here)."
        )

    with span("chunking", inputs={
        "input": str(input_pkl), "chunker": "docling HybridChunker",
        "tokenizer": EMBED_MODEL_ID, "max_tokens": MAX_TOKENS,
        "merge_peers": True, "merge_list_items": True,
    }) as sp:
        with open(input_pkl, "rb") as f:
            docs = pickle.load(f)

        chunker = build_chunker()
        chunks = list(chunker.chunk(dl_doc=docs))
        print(f"Total chunks created: {len(chunks)}")

        documents = []   # the actual chunk text (with context prepended)
        metadatas = []   # metadata dict per chunk

        for chunk in chunks:
            documents.append(chunker.contextualize(chunk=chunk))
            metadatas.append(slim_metadata(chunk))

        data = {
            "documents": documents,
            "metadatas": metadatas,
        }

        with open(output_pkl, "wb") as f:
            pickle.dump(data, f)

        # What the chunker produced, for the trace
        token_counts = [chunker.tokenizer.count_tokens(text) for text in documents]
        label_counts = Counter(label for m in metadatas for label in m["labels"])
        sp.set(
            chunks=len(documents),
            output=str(output_pkl),
            tokens_per_chunk={
                "min": min(token_counts, default=0),
                "avg": round(sum(token_counts) / max(len(token_counts), 1), 1),
                "max": max(token_counts, default=0),
                "over_limit": sum(1 for t in token_counts if t > MAX_TOKENS),
            },
            chunks_containing_label=dict(label_counts.most_common()),
            sample_chunks=[
                {"chunk": i, "pages": metadatas[i]["pages"], "headings": metadatas[i]["headings"],
                 "tokens": token_counts[i], "text": preview(documents[i], 500)}
                for i in range(min(3, len(documents)))
            ],
        )

    print(f"Saved '{output_pkl}' with {len(documents)} chunks.")
    return data


if __name__ == "__main__":
    run_chunking()
