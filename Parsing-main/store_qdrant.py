"""
STEP 3: STORE DENSE + SPARSE EMBEDDINGS IN QDRANT
--------------------------------------------------
- Input  : output/documents/<pdf>_<hash>/chunks/chunked_data.pkl (from chunking.py)
- Output : Populated dual-vector collection in Qdrant

This script:
1. Loads document chunks and metadata.
2. Dynamically derives and sanitizes a collection name from the PDF filename.
3. Configures a dual-vector Qdrant collection (named 'dense' and 'sparse').
4. Creates payload indexes for fast metadata pre-filtering.
5. In batches of STORE_BATCH_SIZE chunks: generates Dense (bge-m3) and
   Sparse BM25 (FastEmbed) embeddings and upserts them into Qdrant.

Usage:
    python store_qdrant.py
    (or import run_storage() from pipeline.py)
"""

import pickle
import sys
import uuid
import os
import re
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from tracing import span, preview

from embedder import DenseEmbedder, get_dense_embedder, EMBED_DEVICE
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    PointStruct,
    SparseVector,
    PayloadSchemaType,
    Modifier,
)

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Paths
# -----------------------------
# Per-PDF folders: output/documents/<pdf>_<hash>/chunks/chunked_data.pkl.
# pipeline.py / the app pass the path; standalone runs use the newest one.
DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "output" / "documents"


def latest_chunks_pkl() -> Path:
    candidates = sorted(DOCUMENTS_DIR.glob("*/chunks/chunked_data.pkl"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No chunked documents in '{DOCUMENTS_DIR}'. Run chunking.py first.")
    return candidates[0]

# Chunks embedded + upserted per batch (bounded memory, visible progress,
# and keeps each Qdrant request well under its payload size limit).
STORE_BATCH_SIZE = int(os.getenv("STORE_BATCH_SIZE", 256))

DENSE_MODEL_ID = "BAAI/bge-m3"
SPARSE_MODEL_ID = "Qdrant/bm25"

_dense_model = None
_sparse_model = None


def get_dense_model() -> DenseEmbedder:
    """Returns the shared bge-m3 embedder (NPU / GPU via OpenVINO, or PyTorch
    CPU; see embedder.py). query.py uses the same instance, so the model is
    loaded only once per process."""
    global _dense_model
    if _dense_model is None:
        _dense_model = get_dense_embedder()
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        query_mod = sys.modules.get("query")
        _sparse_model = getattr(query_mod, "sparse_model", None) or SparseTextEmbedding(model_name=SPARSE_MODEL_ID)
    return _sparse_model


def sanitize_collection_name(filename: str) -> str:
    """Converts a PDF filename into a valid Qdrant collection name.

    Example: 'Sustainability Report 2023.pdf' -> 'sustainability_report_2023'
    """
    base_name = os.path.splitext(os.path.basename(filename))[0]
    clean_name = re.sub(r'[^a-zA-Z0-9_-]', '_', base_name).lower().strip('_')
    return clean_name or "default_collection"


def run_storage(
    input_pkl: Path = None,
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> str:
    """Embeds chunked data and upserts it into a Qdrant collection.

    Parameters
    ----------
    input_pkl : Path, optional
        Path to chunked_data.pkl produced by chunking.py.
    qdrant_host, qdrant_port : connection details for the local Qdrant instance.

    Returns
    -------
    str: the name of the Qdrant collection that was created/populated.
    """
    input_pkl = Path(input_pkl) if input_pkl else latest_chunks_pkl()

    if not input_pkl.exists():
        raise FileNotFoundError(
            f"'{input_pkl}' not found. Run chunking.py first (or pass its output path here)."
        )

    # -----------------------------
    # 1. Load Chunks
    # -----------------------------
    with open(input_pkl, "rb") as f:
        data = pickle.load(f)

    documents = data["documents"]
    metadatas = data["metadatas"]

    raw_filename = metadatas[0].get("filename", "document.pdf")
    collection_name = sanitize_collection_name(raw_filename)

    print(f"Loaded {len(documents)} document chunks from '{raw_filename}'.")
    print(f"Target Collection Name: '{collection_name}'")

    total = len(documents)
    n_batches = (total + STORE_BATCH_SIZE - 1) // STORE_BATCH_SIZE

    with span("embedding_and_storage", inputs={
        "input": str(input_pkl), "chunks": total, "collection": collection_name,
        "dense_model": DENSE_MODEL_ID, "dense_device": EMBED_DEVICE, "sparse_model": SPARSE_MODEL_ID,
        "batch_size": STORE_BATCH_SIZE, "batches": n_batches,
        "qdrant": f"{qdrant_host}:{qdrant_port}",
    }) as storage_span:
        dense_model = get_dense_model()
        sparse_model = get_sparse_model()

        # -----------------------------
        # 2. Configure Dual-Vector Collection in Qdrant (+ payload indexes)
        # -----------------------------
        client = QdrantClient(host=qdrant_host, port=qdrant_port)
        with span("qdrant_create_collection", run_type="tool",
                  inputs={"collection": collection_name}) as setup_span:
            recreated = client.collection_exists(collection_name)
            if recreated:
                print(f"Collection '{collection_name}' already exists. Recreating...")
                client.delete_collection(collection_name)

            client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": VectorParams(size=1024, distance=Distance.COSINE)  # bge-m3 dimension
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        modifier=Modifier.IDF  # required for correct BM25 scoring
                    )
                }
            )
            print(f"Created Qdrant collection '{collection_name}' (sparse vector uses IDF modifier).")

            # Payload indexes for fast metadata pre-filtering
            for field, schema in (("pages", PayloadSchemaType.INTEGER),
                                  ("labels", PayloadSchemaType.KEYWORD),
                                  ("filename", PayloadSchemaType.KEYWORD)):
                client.create_payload_index(collection_name=collection_name,
                                            field_name=field, field_schema=schema)
            print("Created payload indexes for 'pages', 'labels', and 'filename'.")
            setup_span.set(replaced_existing=recreated,
                           dense_vector={"name": "dense", "size": 1024, "distance": "cosine"},
                           sparse_vector={"name": "sparse", "modifier": "IDF (BM25)"},
                           payload_indexes=["pages", "labels", "filename"])

        # -----------------------------
        # 3. Embed (dense bge-m3 + sparse BM25) & upsert, batch by batch
        # -----------------------------
        uploaded = 0
        for b, start in enumerate(range(0, total, STORE_BATCH_SIZE), start=1):
            batch_docs = documents[start:start + STORE_BATCH_SIZE]
            batch_meta = metadatas[start:start + STORE_BATCH_SIZE]

            with span(f"embed_batch {b}/{n_batches}",
                      inputs={"chunks": f"{start}-{start + len(batch_docs) - 1}", "count": len(batch_docs)}):
                with span("dense_embedding", run_type="embedding",
                          inputs={"model": DENSE_MODEL_ID, "device": dense_model.label,
                                  "texts": len(batch_docs), "first_text": preview(batch_docs[0], 300)},
                          metadata={"ls_model_name": DENSE_MODEL_ID}) as dsp:
                    dense_embeddings = dense_model.encode(batch_docs, normalize_embeddings=True)
                    dsp.set(vectors=len(dense_embeddings), dimensions=int(dense_embeddings.shape[1]),
                            normalized=True,
                            first_vector_head=[round(float(x), 4) for x in dense_embeddings[0][:8]])

                with span("sparse_embedding", run_type="embedding",
                          inputs={"model": SPARSE_MODEL_ID, "texts": len(batch_docs),
                                  "first_text": preview(batch_docs[0], 300)},
                          metadata={"ls_model_name": SPARSE_MODEL_ID}) as ssp:
                    sparse_embeddings = list(sparse_model.embed(batch_docs))
                    nnz = [len(e.indices) for e in sparse_embeddings]
                    first = sparse_embeddings[0]
                    ssp.set(vectors=len(sparse_embeddings),
                            nonzero_terms_per_chunk={"min": min(nnz), "avg": round(sum(nnz) / len(nnz), 1), "max": max(nnz)},
                            first_vector_head={"indices": first.indices[:8].tolist(),
                                               "values": [round(float(v), 4) for v in first.values[:8]]})

                points = [
                    PointStruct(
                        # Deterministic ID (filename + chunk index): re-running a
                        # batch overwrites its points instead of duplicating them.
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{raw_filename}::{start + i}")),
                        vector={
                            "dense": dense_emb.tolist(),
                            "sparse": SparseVector(
                                indices=sparse_emb.indices.tolist(),
                                values=sparse_emb.values.tolist()
                            )
                        },
                        payload={"text": doc, **meta}
                    )
                    for i, (dense_emb, sparse_emb, doc, meta) in enumerate(
                        zip(dense_embeddings, sparse_embeddings, batch_docs, batch_meta)
                    )
                ]
                with span("qdrant_upsert", run_type="tool",
                          inputs={"collection": collection_name, "points": len(points)}) as usp:
                    result = client.upsert(collection_name=collection_name, points=points)
                    usp.set(status=str(getattr(result, "status", result)), points=len(points))

            uploaded += len(points)
            msg = f"Embedded & stored {uploaded}/{total} chunks (batch {b}/{n_batches})."
            print(f"[Store] {msg}")
            if progress_callback:
                progress_callback(b, n_batches, msg)

        print(f"\n[SUCCESS] Uploaded {uploaded} points to collection '{collection_name}'.")
        info = client.get_collection(collection_name)
        print(f"Total points stored in '{collection_name}': {info.points_count}")
        storage_span.set(collection=collection_name, points_uploaded=uploaded,
                         points_in_collection=info.points_count)

    return collection_name


if __name__ == "__main__":
    run_storage()
