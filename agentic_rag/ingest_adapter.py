"""
INGESTION ADAPTER MODULE
-------------------------
Bridges the Streamlit UI with your teammate's offline ingestion pipeline (Parsing-main).
Allows users to upload PDFs directly from the UI, triggers Docling parsing,
Hybrid Chunking, Embedding generation, and Qdrant storage.
"""

import os
import sys
from pathlib import Path
from typing import Callable, Optional

# (stage, fraction_of_stage_done, message) -> None
ProgressCallback = Callable[[str, float, str], None]

# Disable Hugging Face symlinks & PyTorch Dynamo/Inductor JIT compilers on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCHINDUCTOR_DISABLE"] = "1"

# Add Parsing-main to sys.path so we can import parse, chunking, store_qdrant
PARSING_MAIN_DIR = Path(__file__).resolve().parent.parent / "Parsing-main"
if str(PARSING_MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(PARSING_MAIN_DIR))

# Import the ingestion pipeline (parse -> chunk -> embed/store, traced in LangSmith)
from pipeline import run_pipeline  # type: ignore


def ingest_uploaded_pdf(uploaded_file, progress_callback: Optional[ProgressCallback] = None) -> str:
    """
    Saves a Streamlit UploadedFile to the input directory,
    runs the full parsing -> chunking -> embedding pipeline,
    and returns the resulting Qdrant collection name.

    Parsing runs in page batches that are checkpointed to disk, so if the
    run is interrupted, uploading the same PDF again resumes where it stopped.

    Parameters
    ----------
    uploaded_file : st.runtime.uploaded_file_manager.UploadedFile
        The file object uploaded via Streamlit st.file_uploader().
    progress_callback : callable(stage, fraction, message), optional
        Called with stage in {"parse", "chunk", "store"}, a 0..1 fraction of
        that stage, and a human-readable status message.

    Returns
    -------
    str
        The name of the newly created/populated Qdrant collection.
    """
    # Ensure input folder exists
    input_dir = PARSING_MAIN_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded file (basename only, so a crafted name can't escape input/)
    target_path = input_dir / Path(uploaded_file.name).name
    with open(target_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    print(f"[IngestAdapter] Saved uploaded file to: {target_path}")
    return _run_pipeline(target_path, progress_callback)


def _run_pipeline(pdf_path: Path, progress_callback: Optional[ProgressCallback]) -> str:
    # Every PDF gets its own output folder, so uploads never overwrite each other.
    return run_pipeline(pdf_path, progress_callback=progress_callback)


def ingest_local_pdf(pdf_path: Path, progress_callback: Optional[ProgressCallback] = None) -> str:
    """
    Ingests an existing local PDF file using the teammate's pipeline.

    Parameters
    ----------
    pdf_path : Path
        Absolute or relative path to the target PDF file.

    Returns
    -------
    str
        The resulting Qdrant collection name.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    print(f"[IngestAdapter] Processing local PDF: {pdf_path}")
    return _run_pipeline(pdf_path, progress_callback)
