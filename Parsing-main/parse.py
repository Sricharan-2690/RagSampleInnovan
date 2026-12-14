"""
STEP 1: PARSING (LOCAL VERSION, BATCHED + RESUMABLE)
-----------------------------------------------------
Input  : first PDF found in ./input/
Output : one folder per PDF, output/documents/<pdf-name>_<content-hash>/
           batches/pages_XXXX-YYYY.pkl   (per-batch checkpoints)
           parsed/sample_doc.pkl         (docling Document object)
           parsed/result.md + parsed/images/
           parsed/result.json
         Uploading another PDF never overwrites a previous PDF's results.

Large PDFs are parsed in page batches (PARSE_BATCH_SIZE pages at a time,
default 20). Each finished batch is saved to disk immediately, so:
  - memory stays bounded (only one batch of pages is held at a time),
  - if the run crashes or is stopped, re-running skips every batch that
    is already saved and continues from the first missing one,
  - if the VLM fails on one batch, only that batch is retried without
    picture descriptions (instead of restarting the whole document).
When all batches are done they are merged into one document and saved
exactly as before, so chunking.py / store_qdrant.py are unchanged.

Usage:
    python parse.py
    (or import run_parsing() from pipeline.py to chain it with the rest
    of the pipeline)

NOTE: install dependencies first (see requirements.txt):
    pip install -r requirements.txt

LangSmith Integration:
    Set the following environment variables (or add to .env):
        LANGSMITH_TRACING=true
        LANGSMITH_API_KEY=<your_langsmith_api_key>
        LANGSMITH_PROJECT=pdf-rag-pipeline
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCHINDUCTOR_DISABLE"] = "1"

import sys
# Windows consoles/redirected logs default to cp1252, which crashes on
# characters like "≥" in VLM captions. Force UTF-8 and never fail on output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import base64
import hashlib
import io
import itertools
import pickle
import re
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from tracing import span, preview, ContextThreadPoolExecutor
from pypdf import PdfReader

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    PictureDescriptionVlmOptions,
    EasyOcrOptions,
)
try:
    from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
except ImportError:  # older docling versions
    from docling.datamodel.pipeline_options import AcceleratorOptions, AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling_core.types.doc import DoclingDocument, ImageRefMode, DescriptionAnnotation
from docling_core.types.doc.items.picture.meta import PictureMeta
from docling_core.types.doc.common.meta import DescriptionMetaField

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Paths
# -----------------------------
INPUT_DIR = Path("input")
# Every PDF gets its own folder under here (see get_document_dir). Anchored to
# the project root so it doesn't depend on which folder you run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", str(PROJECT_ROOT / "output" / "documents")))
# Where batch checkpoints lived before per-PDF folders (migrated automatically).
LEGACY_BATCHES_DIR = PROJECT_ROOT / "output" / "parsed" / "batches"

# -----------------------------
# Batching / performance settings
# -----------------------------
# Pages converted per batch. Smaller = less memory + finer-grained resume.
PARSE_BATCH_SIZE = int(os.getenv("PARSE_BATCH_SIZE", 20))
# CPU threads docling may use (docling's own default is only 4).
PARSE_NUM_THREADS = int(os.getenv("PARSE_NUM_THREADS", os.cpu_count() or 4))

# (done_batches, total_batches, message) -> None
ProgressCallback = Callable[[int, int, str], None]

# -----------------------------
# Picture captioning backend
# -----------------------------
# "groq"  : caption pictures via the Groq API (fast: seconds per image, runs in
#           parallel, rotates across GROQ_API_KEY + GROQ_EXTRA_API_KEYS).
# "local" : caption with the local Qwen2.5-VL-3B through docling (slow on CPU:
#           minutes per image), no data leaves the machine.
GROQ_CAPTION_KEYS = [
    k.strip()
    for k in [os.getenv("GROQ_API_KEY", "")] + os.getenv("GROQ_EXTRA_API_KEYS", "").split(",")
    if k.strip()
]
CAPTION_BACKEND = os.getenv("CAPTION_BACKEND", "groq" if GROQ_CAPTION_KEYS else "local").lower()
GROQ_CAPTION_MODEL = os.getenv("GROQ_CAPTION_MODEL", "qwen/qwen3.8-27b")
CAPTION_AREA_THRESHOLD = 0.10   # only caption pictures covering >= 10% of their page
CAPTION_MAX_TOKENS = 300
CAPTION_MAX_IMAGE_SIDE = 1024   # downscale very large crops before upload

PICTURE_DESCRIPTION_PROMPT = """
Analyze this image from a PDF document and generate a detailed, factual description.

Instructions:
1. Identify the type of visual (chart, graph, pie chart, table, diagram, flowchart, infographic, photograph, illustration, map, etc.).
2. Describe the overall purpose of the visual.
3. Extract all visible titles, labels, legends, axis names, and important text.
4. If it is a chart or graph:
   - Identify the chart type.
   - Describe the variables being compared.
   - Explain the overall trends and patterns.
   - Mention the highest, lowest, increases, decreases, peaks, and outliers.
   - Mention any numerical values that are clearly visible.
5. If it is a pie chart:
   - Identify each category.
   - Mention percentages or proportions if visible.
   - Describe the largest and smallest segments.
6. If it is a table:
   - Summarize the table.
   - Mention important rows, columns, and values.
7. If it is a diagram or flowchart:
   - Explain the components.
   - Describe relationships and flow between elements.
8. If it is an infographic or illustration:
   - Describe the important visual elements.
   - Explain the main message being communicated.
9. Do not invent or estimate values that are not visible.
10. Produce a concise but information-rich description suitable for semantic search and Retrieval-Augmented Generation (RAG).

Return only the description.
"""


def find_input_pdf(input_dir: Path = INPUT_DIR) -> Path:
    """Picks the PDF to parse from the input folder."""
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input folder '{input_dir}' does not exist. "
            f"Create it and drop a PDF file inside."
        )

    pdfs = sorted(input_dir.glob("*.pdf"))

    if not pdfs:
        raise FileNotFoundError(
            f"No PDF found in '{input_dir}'. Drop a PDF file in there and re-run."
        )

    if len(pdfs) == 1:
        print(f"Found 1 PDF in '{input_dir}': '{pdfs[0].name}'")
        return pdfs[0]

    print(f"\nMultiple PDFs found in '{input_dir}':")
    for idx, pdf in enumerate(pdfs, start=1):
        print(f"  [{idx}] {pdf.name}")

    selection = input(f"\nSelect a PDF to parse (1-{len(pdfs)} or type the filename): ").strip()

    if selection.isdigit() and 1 <= int(selection) <= len(pdfs):
        return pdfs[int(selection) - 1]

    for pdf in pdfs:
        if pdf.name.lower() in (selection.lower(), f"{selection.lower()}.pdf"):
            return pdf

    raise ValueError(
        f"'{selection}' is not a valid index or filename. "
        f"Valid options: {[p.name for p in pdfs]}"
    )


def build_converter(enable_vlm: bool = True) -> DocumentConverter:
    """Configures the docling pipeline: OCR, table structure extraction,
    and optional VLM-based picture description."""
    options = PdfPipelineOptions()
    options.do_ocr = True
    options.do_table_structure = True
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    options.table_structure_options.do_cell_matching = True
    # Full-page images are not used downstream and cost several GB of RAM on
    # long PDFs. Picture crops (needed by the VLM and markdown export) are
    # still generated below.
    options.generate_page_images = False
    options.generate_picture_images = True
    options.accelerator_options = AcceleratorOptions(
        num_threads=PARSE_NUM_THREADS, device=AcceleratorDevice.AUTO
    )
    options.images_scale = 1.5
    options.ocr_options = EasyOcrOptions(lang=["en"], force_full_page_ocr=False)

    if enable_vlm:
        try:
            options.do_picture_description = True
            options.picture_description_options = PictureDescriptionVlmOptions(
                repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
                prompt=PICTURE_DESCRIPTION_PROMPT,
                # Only caption figures covering >= 10% of the page (was 0.05);
                # smaller icons/figures are skipped. Set to 0.0 to describe ALL images.
                picture_area_threshold=0.10,
                # Resolution of the crop sent to the VLM (docling default 2.0).
                # 1.0 = ~1/4 the vision tokens -> much faster prefill on CPU.
                scale=1.0,
                generation_config={
                    # Caption length cap (was 256). Generation is the slowest
                    # VLM step on CPU, so this roughly halves time per image.
                    "max_new_tokens": 128,
                    "do_sample": False,
                },
            )
        except Exception as e:
            print(f"[Notice] Could not attach VLM options ({e}). Continuing with standard layout parsing.")
            options.do_picture_description = False
    else:
        options.do_picture_description = False

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


# Converters are cached so models (layout, TableFormer, OCR, VLM) load once
# per process instead of once per batch / per upload.
_CONVERTERS: dict[bool, DocumentConverter] = {}
# Held while a converter is built and its models load, so a PDF uploaded while
# the startup preload is still running waits for it instead of loading twice.
_CONVERTER_LOCK = threading.Lock()


def get_converter(enable_vlm: bool) -> DocumentConverter:
    with _CONVERTER_LOCK:
        if enable_vlm not in _CONVERTERS:
            converter = build_converter(enable_vlm=enable_vlm)
            # Load the layout, TableFormer and EasyOCR models now (docling
            # otherwise loads them lazily inside the first convert()).
            converter.initialize_pipeline(InputFormat.PDF)
            _CONVERTERS[enable_vlm] = converter
        return _CONVERTERS[enable_vlm]


def preload_models() -> float:
    """Loads the docling models the current caption backend will use, so the
    first PDF doesn't pay the load time. Returns the seconds it took.
    Groq captions -> layout + TableFormer + EasyOCR (no local VLM, ~7 GB saved).
    Local captions -> the same plus Qwen2.5-VL."""
    t0 = time.perf_counter()
    get_converter(enable_vlm=(CAPTION_BACKEND != "groq"))
    seconds = time.perf_counter() - t0
    print(f"[Parse] Docling models preloaded in {seconds:.1f}s "
          f"(caption backend: {CAPTION_BACKEND}).", flush=True)
    return seconds


# -----------------------------
# Groq picture captioning (key rotation + retries)
# -----------------------------
_key_cycle = itertools.cycle(GROQ_CAPTION_KEYS) if GROQ_CAPTION_KEYS else None
_key_lock = threading.Lock()


def _next_key() -> str:
    with _key_lock:
        return next(_key_cycle)


def _picture_area_fraction(doc: DoclingDocument, pic) -> float:
    if not pic.prov:
        return 0.0
    prov = pic.prov[0]
    page = doc.pages.get(prov.page_no)
    if not page or not page.size or not page.size.width or not page.size.height:
        return 0.0
    return prov.bbox.area() / (page.size.width * page.size.height)


def _caption_one(image, label: str, page=None, area: float = 0.0) -> Optional[str]:
    """Captions one PIL image via Groq. Rotates keys on rate limits / errors.
    Traced as an LLM run: prompt, image size, caption, tokens, attempts."""
    original_size = image.size
    if max(image.size) > CAPTION_MAX_IMAGE_SIDE:
        image = image.copy()
        image.thumbnail((CAPTION_MAX_IMAGE_SIDE, CAPTION_MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    # The base64 image itself is not sent to LangSmith (MBs per picture);
    # the trace shows its size instead.
    image_note = (f"[image: {label}, page {page}, {image.size[0]}x{image.size[1]} px sent "
                  f"(original {original_size[0]}x{original_size[1]}), {len(buf.getvalue()) // 1024} KB, "
                  f"{area:.0%} of page]")
    with span("caption_image", run_type="llm",
              inputs={"messages": [{"role": "user", "content": PICTURE_DESCRIPTION_PROMPT + "\n" + image_note}]},
              metadata={"ls_provider": "groq", "ls_model_name": GROQ_CAPTION_MODEL,
                        "ls_max_tokens": CAPTION_MAX_TOKENS, "page": page}) as sp:
        text, info = _caption_request(data_url, label)
        sp.set(choices=[{"message": {"role": "assistant", "content": text or ""}}], **info)
        return text


def _caption_request(data_url: str, label: str):
    """Calls Groq with key rotation/retries. Returns (caption or None, trace info)."""
    from groq import Groq, RateLimitError, APIStatusError, APIConnectionError, APITimeoutError

    info = {"attempts": 0, "rate_limited": 0, "errors": []}
    attempts = max(6, 3 * len(GROQ_CAPTION_KEYS))
    for attempt in range(1, attempts + 1):
        key = _next_key()
        info["attempts"] = attempt
        info["api_key_no"] = GROQ_CAPTION_KEYS.index(key) + 1  # which of the keys, never the key
        try:
            resp = Groq(api_key=key, max_retries=0, timeout=90).chat.completions.create(
                model=GROQ_CAPTION_MODEL,
                max_tokens=CAPTION_MAX_TOKENS,
                temperature=0.0,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PICTURE_DESCRIPTION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
            )
            text = resp.choices[0].message.content or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            if resp.usage:
                info["usage_metadata"] = {
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                }
            info["finish_reason"] = resp.choices[0].finish_reason
            return text or None, info
        except RateLimitError as e:
            # Token-per-minute limit hit on this key: wait a little, try the next key.
            wait = 0.0
            try:
                wait = float(e.response.headers.get("retry-after", 0))
            except Exception:
                pass
            wait = min(max(wait, 2.0 * attempt / max(len(GROQ_CAPTION_KEYS), 1)), 30.0)
            info["rate_limited"] += 1
            print(f"[Caption] {label}: rate limited (attempt {attempt}/{attempts}), retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
        except (APIConnectionError, APITimeoutError, APIStatusError) as e:
            print(f"[Caption] {label}: {type(e).__name__} (attempt {attempt}/{attempts})", flush=True)
            info["errors"].append(type(e).__name__)
            time.sleep(min(2 * attempt, 20))
    print(f"[Caption] {label}: giving up after {attempts} attempts; picture left without caption.", flush=True)
    return None, info


def caption_pictures_groq(doc: DoclingDocument, batch_label: str = "") -> tuple[int, int]:
    """Adds Groq captions to every picture >= CAPTION_AREA_THRESHOLD of its page,
    stored exactly like docling's own VLM captions (meta.description + a
    DescriptionAnnotation), so markdown export and chunking pick them up.
    Returns (captioned, eligible)."""
    targets = []
    for i, pic in enumerate(doc.pictures):
        area = _picture_area_fraction(doc, pic)
        if area < CAPTION_AREA_THRESHOLD:
            continue
        img = pic.get_image(doc)
        if img is None:
            continue
        targets.append((i, pic, img, area))

    if not targets:
        return 0, 0

    with span("caption_images", inputs={
        "pictures_in_batch": len(doc.pictures), "eligible": len(targets),
        "area_threshold": CAPTION_AREA_THRESHOLD, "model": GROQ_CAPTION_MODEL,
        "api_keys": len(GROQ_CAPTION_KEYS),
    }) as sp:
        done, captions = _caption_targets(targets, batch_label)
        sp.set(captioned=done, eligible=len(targets), failed=len(targets) - done, captions=captions)
    return done, len(targets)


def _caption_targets(targets, batch_label: str):

    print(f"[Caption] {batch_label}: captioning {len(targets)} pictures via Groq "
          f"({GROQ_CAPTION_MODEL}, {len(GROQ_CAPTION_KEYS)} keys)...", flush=True)

    def work(item):
        i, pic, img, area = item
        page = pic.prov[0].page_no if pic.prov else "?"
        return item, _caption_one(img, f"picture {i}", page=page, area=area)

    done = 0
    captions = []
    # ContextThreadPoolExecutor keeps each caption span nested under this batch.
    with ContextThreadPoolExecutor(max_workers=max(1, len(GROQ_CAPTION_KEYS))) as pool:
        for (i, pic, _img, _area), text in pool.map(work, targets):
            page = pic.prov[0].page_no if pic.prov else None
            captions.append({"picture": i, "page": page, "caption": preview(text, 200) if text else None})
            if not text:
                continue
            meta = pic.meta or PictureMeta()
            meta.description = DescriptionMetaField(text=text, created_by=GROQ_CAPTION_MODEL)
            pic.meta = meta
            pic.annotations.append(
                DescriptionAnnotation(text=text, provenance=GROQ_CAPTION_MODEL)
            )
            done += 1
            print(f"[Caption]   {done}/{len(targets)} done (picture {i})", flush=True)
    return done, captions


def document_id(pdf_path: Path) -> str:
    """Stable id for one exact PDF: cleaned-up name + first 10 hex chars of the
    SHA-1 of its bytes. Same file -> same id (from any folder); a different or
    edited file with the same name -> a different id."""
    pdf_path = Path(pdf_path)
    sha = hashlib.sha1()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", pdf_path.stem)[:60]
    return f"{safe_stem}_{sha.hexdigest()[:10]}"


def get_document_dir(pdf_path: Path, root: Path = None) -> Path:
    """Per-PDF output folder:
        output/documents/<document_id>/
            batches/  pages_XXXX-YYYY.pkl   (resumable parse checkpoints)
            parsed/   sample_doc.pkl, result.md, result.json, images/
            chunks/   chunked_data.pkl
    """
    return Path(root or DOCUMENTS_DIR) / document_id(pdf_path)


def _migrate_legacy_batches(doc_dir: Path):
    """Batches used to live in output/parsed/batches/<document_id>/. Move them
    into the per-PDF folder so already-parsed PDFs are not parsed again."""
    legacy = LEGACY_BATCHES_DIR / doc_dir.name
    target = doc_dir / "batches"
    if legacy.is_dir() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy), str(target))
        print(f"[Parse] Moved existing batch checkpoints from '{legacy}' to '{target}'.")


def convert_batch(pdf_path: Path, start: int, end: int) -> DoclingDocument:
    """Converts pages [start, end] (1-based, inclusive). If the VLM fails,
    only this batch is retried without picture descriptions."""
    def on_progress(event):
        """Prints each page as docling finishes it, plus picture-captioning progress."""
        kind = getattr(getattr(event, "kind", None), "value", "")
        if kind == "page_completed":
            status = "ok" if event.success else "FAILED"
            print(f"[Parse]   page {event.page_no} parsed ({status}) "
                  f"[{event.completed_pages}/{event.total_pages} in this batch]", flush=True)
        elif kind == "enrichment_progress":
            print(f"[Parse]   {event.label}: {event.completed_items}/{event.total_items}", flush=True)

    print(f"[Parse] Parsing pages {start}-{end} ...", flush=True)

    def docling_convert(enable_vlm: bool) -> DoclingDocument:
        with span("docling_convert", inputs={
            "pages": f"{start}-{end}", "layout_model": "docling layout", "ocr": "EasyOCR (en, only where no text layer)",
            "tables": "TableFormer ACCURATE", "local_vlm_captions": enable_vlm, "threads": PARSE_NUM_THREADS,
        }) as sp:
            doc = get_converter(enable_vlm).convert(
                str(pdf_path), page_range=(start, end), progress_callback=on_progress
            ).document
            sp.set(**document_stats(doc), markdown_preview=preview(doc.export_to_markdown(), 2000))
            return doc

    if CAPTION_BACKEND == "groq":
        # Layout/OCR/tables locally (no local VLM), then captions via Groq API.
        doc = docling_convert(False)
        captioned, eligible = caption_pictures_groq(doc, batch_label=f"pages {start}-{end}")
        if eligible:
            print(f"[Caption] pages {start}-{end}: {captioned}/{eligible} pictures captioned.", flush=True)
        return doc

    try:
        return docling_convert(True)
    except Exception as e:
        print(f"\n[Notice] VLM failed on pages {start}-{end} ({e}). "
              f"Retrying this batch without picture descriptions...")
        return docling_convert(False)


def document_stats(doc: DoclingDocument) -> dict:
    """What docling found in a (batch) document — shown as span outputs."""
    labels = Counter(getattr(t.label, "value", str(t.label)) for t in doc.texts)
    return {
        "pages": len(doc.pages),
        "text_items": len(doc.texts),
        "tables": len(doc.tables),
        "pictures": len(doc.pictures),
        "pictures_with_caption": sum(1 for p in doc.pictures if p.meta and p.meta.description),
        "items_by_label": dict(labels.most_common()),
    }


def run_parsing(
    pdf_path: Path = None,
    doc_dir: Path = None,
    batch_size: int = PARSE_BATCH_SIZE,
    progress_callback: Optional[ProgressCallback] = None,
):
    """Parses a PDF in page batches, checkpointing every batch to disk, then
    merges the batches and saves the results into the PDF's own folder
    (see get_document_dir), so different PDFs never overwrite each other.
    Re-running after a crash resumes from the first batch not saved yet."""
    pdf_path = Path(pdf_path) if pdf_path else find_input_pdf()
    doc_dir = Path(doc_dir) if doc_dir else get_document_dir(pdf_path)
    _migrate_legacy_batches(doc_dir)
    output_dir = doc_dir / "parsed"
    output_dir.mkdir(parents=True, exist_ok=True)

    total_pages = len(PdfReader(str(pdf_path)).pages)
    if total_pages == 0:
        raise ValueError(f"'{pdf_path}' has no pages.")
    ranges = [(s, min(s + batch_size - 1, total_pages)) for s in range(1, total_pages + 1, batch_size)]
    batch_dir = doc_dir / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    print(f"Parsing '{pdf_path}' ({total_pages} pages) in {len(ranges)} batches "
          f"of {batch_size} pages, {PARSE_NUM_THREADS} threads.")
    print(f"Batch checkpoints: '{batch_dir}'")

    def report(done: int, msg: str):
        print(f"[Parse] {msg}")
        if progress_callback:
            progress_callback(done, len(ranges), msg)

    with span("parsing", inputs={
        "pdf": pdf_path.name, "total_pages": total_pages, "batch_size": batch_size,
        "batches": len(ranges), "caption_backend": CAPTION_BACKEND,
        "caption_model": GROQ_CAPTION_MODEL if CAPTION_BACKEND == "groq" else "Qwen/Qwen2.5-VL-3B-Instruct",
        "output_dir": str(doc_dir),
    }) as parsing_span:
        batch_docs = []
        started = time.time()
        converted_this_run = 0
        for idx, (start, end) in enumerate(ranges, start=1):
            batch_file = batch_dir / f"pages_{start:04d}-{end:04d}.pkl"

            with span(f"parse_batch pages {start}-{end}",
                      inputs={"batch": f"{idx}/{len(ranges)}", "pages": f"{start}-{end}"}) as batch_span:
                if batch_file.exists():
                    with open(batch_file, "rb") as f:
                        doc = pickle.load(f)
                    batch_docs.append(doc)
                    batch_span.set(status="loaded from checkpoint (already parsed earlier)",
                                   checkpoint=batch_file.name, **document_stats(doc))
                    report(idx, f"Batch {idx}/{len(ranges)} (pages {start}-{end}) already done, loaded from checkpoint.")
                    continue

                t0 = time.time()
                doc = convert_batch(pdf_path, start, end)

                # Write atomically so a crash mid-write never leaves a corrupt checkpoint.
                tmp_file = batch_file.with_suffix(".tmp")
                with open(tmp_file, "wb") as f:
                    pickle.dump(doc, f)
                os.replace(tmp_file, batch_file)
                batch_docs.append(doc)
                batch_span.set(status="parsed", checkpoint=batch_file.name, **document_stats(doc))

            converted_this_run += 1
            avg = (time.time() - started) / converted_this_run
            remaining = sum(1 for s, e in ranges[idx:] if not (batch_dir / f"pages_{s:04d}-{e:04d}.pkl").exists())
            report(idx, f"Batch {idx}/{len(ranges)} (pages {start}-{end}) done in {time.time() - t0:.0f}s, "
                        f"{len(doc.pictures)} pictures. ~{avg * remaining / 60:.0f} min left.")

        # --- Merge batches into a single document and save ---
        with span("merge_and_save", inputs={"batches": len(batch_docs), "output_dir": str(output_dir)}) as save_span:
            if len(batch_docs) == 1:
                document = batch_docs[0]
            else:
                document = DoclingDocument.concatenate(batch_docs)
                # concatenate() drops the origin; chunking.py needs it for the filename.
                document.origin = batch_docs[0].origin

            pkl_path = output_dir / "sample_doc.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump(document, f)

            # Relative artifacts_dir -> images land in parsed/images/ and the
            # markdown links are relative to result.md (no nested output/ folders).
            md_path = output_dir / "result.md"
            document.save_as_markdown(md_path, artifacts_dir=Path("images"),
                                      image_mode=ImageRefMode.REFERENCED)
            document.save_as_json(output_dir / "result.json")
            markdown = md_path.read_text(encoding="utf-8")
            save_span.set(files=[str(pkl_path), str(md_path), str(output_dir / "result.json")],
                          markdown_chars=len(markdown), markdown_preview=preview(markdown, 2000),
                          images_saved=len(list((output_dir / "images").glob("*"))) if (output_dir / "images").exists() else 0)

        stats = document_stats(document)
        parsing_span.set(batches_parsed_now=converted_this_run,
                         batches_from_checkpoint=len(ranges) - converted_this_run,
                         **stats,
                         sample_captions=[preview(p.meta.description.text, 200) for p in document.pictures
                                          if p.meta and p.meta.description][:5])

    print(f"[SUCCESS] Saved parsed document to '{pkl_path}'.")
    return document


if __name__ == "__main__":
    run_parsing()
