"""
LANGSMITH TRACING HELPERS
-------------------------
The single place where custom LangSmith spans are created. Every stage of the
system records its inputs AND its outputs (what it actually produced), so a
trace shows the data flowing through the pipeline, not just timings.

Trace trees produced
--------------------
Ingestion (pipeline.run_pipeline / Streamlit upload):

    ingest_pdf
    ├── parsing
    │   ├── parse_batch pages 1-20
    │   │   ├── docling_convert          (layout, OCR, tables -> counts + markdown preview)
    │   │   └── caption_images
    │   │       └── caption_image (llm)  (one per picture: prompt, caption, tokens)
    │   ├── parse_batch pages 21-40 ...  (or "loaded from checkpoint")
    │   └── merge_and_save
    ├── chunking                          (chunk count, token stats, sample chunks)
    └── embedding_and_storage
        ├── qdrant_create_collection
        └── embed_batch 1/4
            ├── dense_embedding  (bge-m3)     (embedding)
            ├── sparse_embedding (BM25)       (embedding)
            └── qdrant_upsert                 (tool)

Question answering (Streamlit agent; LangChain traces the agent automatically):

    agent_turn                         (AgentExecutor: chat history, final answer)
    ├── ChatGroq                       (LLM inference: prompt, tool-call decision, tokens)
    ├── search_knowledge_base (tool)   (tool input / output text)
    │   └── search (total)             (retriever: final reranked chunks)
    │       ├── extract_metadata_filters (llm)
    │       ├── query_embedding           (embedding)
    │       ├── semantic_search (dense)   (retriever: top hits + cosine scores)
    │       ├── lexical_search (BM25)     (retriever: top hits + BM25 scores)
    │       ├── rrf_fusion                (retriever: fused candidates + RRF scores)
    │       └── rerank (cross-encoder)    (retriever: final order + CE scores)
    └── ChatGroq                       (LLM inference: final answer)

Enable with LANGSMITH_TRACING=true, LANGSMITH_API_KEY, LANGSMITH_PROJECT in .env.
When tracing is off, span() still runs the code; nothing is sent.
"""

import time
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Optional

from langsmith import trace as _ls_trace
from langsmith.utils import ContextThreadPoolExecutor  # thread pool that keeps the parent span

__all__ = ["span", "flush", "preview", "points_to_documents", "ContextThreadPoolExecutor"]

PREVIEW_CHARS = 300
DOC_CHARS = 1200


class Span:
    """Handle yielded by span(): call .set(...) to attach outputs."""

    def __init__(self, run_tree):
        self.run_tree = run_tree
        self.outputs: Dict[str, Any] = {}

    def set(self, **outputs):
        self.outputs.update(outputs)
        return self


@contextmanager
def span(name: str, run_type: str = "chain", inputs: Optional[dict] = None,
         metadata: Optional[dict] = None, tags: Optional[list] = None):
    """Creates a LangSmith run nested under the current one.

    Usage:
        with span("chunking", inputs={...}) as sp:
            ...
            sp.set(chunks=len(chunks))

    Wall-clock seconds are added to the outputs automatically. On an exception
    the run is marked as failed with the error and the exception propagates.
    """
    started = time.perf_counter()
    with _ls_trace(name=name, run_type=run_type, inputs=inputs or {},
                   metadata=metadata, tags=tags) as run_tree:
        sp = Span(run_tree)
        yield sp
        sp.outputs.setdefault("seconds", round(time.perf_counter() - started, 3))
        run_tree.add_outputs(sp.outputs)


def flush():
    """Sends all queued spans now (call at the end of short-lived scripts)."""
    try:
        from langsmith.run_trees import get_cached_client
        get_cached_client().flush()
    except Exception:
        pass
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers
        wait_for_all_tracers()
    except Exception:
        pass


def preview(text: Optional[str], n: int = PREVIEW_CHARS) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + " …"


def points_to_documents(points: Iterable, score_name: str = "score",
                        scores: Optional[Iterable[float]] = None,
                        extra: Optional[Dict[str, Iterable]] = None) -> list:
    """Qdrant points -> LangSmith retriever 'documents' (rendered as a list of
    hits with their text and metadata in the LangSmith UI)."""
    points = list(points)
    scores = list(scores) if scores is not None else [getattr(p, "score", None) for p in points]
    extra = {k: list(v) for k, v in (extra or {}).items()}
    docs = []
    for i, (p, s) in enumerate(zip(points, scores)):
        payload = p.payload or {}
        meta = {
            "rank": i + 1,
            score_name: round(float(s), 4) if s is not None else None,
            "pages": payload.get("pages"),
            "headings": payload.get("headings"),
            "labels": payload.get("labels"),
        }
        for k, values in extra.items():
            meta[k] = values[i]
        docs.append({
            "type": "Document",
            "page_content": preview(payload.get("text"), DOC_CHARS),
            "metadata": meta,
        })
    return docs
