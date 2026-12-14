"""
DENSE EMBEDDER: bge-m3 on the laptop's NPU / integrated GPU via OpenVINO
-------------------------------------------------------------------------
One shared bge-m3 embedder for ingestion (store_qdrant.py) and queries
(query.py). It runs on the device chosen by EMBED_DEVICE in .env:

    EMBED_DEVICE=NPU   (default) Intel AI Boost NPU  - ~11x faster than PyTorch CPU
    EMBED_DEVICE=GPU   Intel integrated graphics     - ~5x faster
    EMBED_DEVICE=CPU   PyTorch on CPU (the original setup)

If the chosen device cannot load the model, it falls back NPU -> GPU -> CPU,
so the app always starts. Everything runs locally: no text leaves the machine.

Vectors match the PyTorch bge-m3 vectors (cosine >= 0.997 on NPU, >= 0.9998 on
GPU, measured on 50 chunks of a real book), so collections embedded before this
change stay valid.

First run only: bge-m3 is converted to OpenVINO format and saved to
models/bge-m3-openvino/ (~1.1 GB, about a minute). The NPU also compiles the
model once (~80 s); OpenVINO caches that in models/openvino-cache/, so later
starts take seconds.

Usage:
    from embedder import get_dense_embedder
    model = get_dense_embedder()
    vecs = model.encode(["text one", "text two"], normalize_embeddings=True)  # (2, 1024)
    vec = model.encode("a query", normalize_embeddings=True)                   # (1024,)
"""

import os
import threading
import time
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from dotenv import load_dotenv

load_dotenv()

MODEL_ID = "BAAI/bge-m3"
DIMENSIONS = 1024
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
OV_MODEL_XML = MODELS_DIR / "bge-m3-openvino" / "bge-m3.xml"
OV_CACHE_DIR = MODELS_DIR / "openvino-cache"

EMBED_DEVICE = os.getenv("EMBED_DEVICE", "NPU").strip().upper()
# The NPU needs one fixed input shape. Chunks are capped at 512 tokens by
# chunking.py (MAX_TOKENS), so 512 fits every chunk; longer text is truncated.
NPU_MAX_TOKENS = 512
# GPU / PyTorch accept any length up to bge-m3's own limit.
MAX_TOKENS = 8192
GPU_BATCH = 8

FALLBACK_ORDER = {"NPU": ["NPU", "GPU", "CPU"], "GPU": ["GPU", "CPU"], "CPU": ["CPU"]}


def _log(msg: str):
    print(f"[Embedder] {msg}", flush=True)


def _convert_to_openvino():
    """One-time: convert PyTorch bge-m3 to OpenVINO IR (fp16 weights) on disk."""
    import torch
    import openvino as ov
    from transformers import AutoModel, AutoTokenizer

    _log(f"First run: converting {MODEL_ID} to OpenVINO format (about a minute)...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    hf = AutoModel.from_pretrained(MODEL_ID).eval()
    example = tok(["example text", "a second, longer example text"], padding=True, return_tensors="pt")
    example = {"input_ids": example["input_ids"], "attention_mask": example["attention_mask"]}
    with torch.no_grad():
        ov_model = ov.convert_model(hf, example_input=example)
    OV_MODEL_XML.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(OV_MODEL_XML), compress_to_fp16=True)
    tok.save_pretrained(str(OV_MODEL_XML.parent))
    del hf, ov_model
    _log(f"Saved OpenVINO model to '{OV_MODEL_XML.parent}' in {time.perf_counter() - t0:.0f}s.")


class OpenVinoBgeM3:
    """bge-m3 on an OpenVINO device (NPU or GPU): CLS pooling + L2 normalize,
    the same as the sentence-transformers bge-m3 config."""

    def __init__(self, device: str):
        import openvino as ov
        from transformers import AutoTokenizer

        if not OV_MODEL_XML.exists():
            _convert_to_openvino()

        core = ov.Core()
        if device not in core.available_devices:
            raise RuntimeError(f"OpenVINO does not see a {device} on this machine "
                               f"(available: {core.available_devices}).")
        OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})

        model = core.read_model(str(OV_MODEL_XML))
        self.input_names = [i.get_any_name() for i in model.inputs]
        self.static = device == "NPU"
        if self.static:
            model.reshape({name: [1, NPU_MAX_TOKENS] for name in self.input_names})

        t0 = time.perf_counter()
        self.compiled = core.compile_model(model, device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(OV_MODEL_XML.parent))
        self.device = device
        self.label = f"OpenVINO {device} ({core.get_property(device, 'FULL_DEVICE_NAME')})"
        # One inference at a time: ingestion and chat queries can run in
        # different Streamlit threads and share this compiled model.
        self._lock = threading.Lock()
        compile_s = time.perf_counter() - t0
        # The first inference on the NPU/GPU sets up the device and is slow;
        # do it now so the first chat query or chunk batch doesn't pay for it.
        t0 = time.perf_counter()
        self._run(["warm-up"])
        _log(f"{self.label} ready (compiled in {compile_s:.1f}s, warm-up {time.perf_counter() - t0:.1f}s).")

    def _run(self, texts: List[str]) -> np.ndarray:
        if self.static:
            enc = self.tokenizer(texts, padding="max_length", truncation=True,
                                 max_length=NPU_MAX_TOKENS, return_tensors="np")
        else:
            enc = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=MAX_TOKENS, return_tensors="np")
        feed = {name: enc[name] for name in self.input_names if name in enc}
        with self._lock:
            hidden = self.compiled(feed)[0]
        return hidden[:, 0].astype(np.float32)  # CLS token

    def embed(self, texts: List[str]) -> np.ndarray:
        if self.static:  # NPU: fixed shape [1, 512], one text per call
            return np.vstack([self._run([t]) for t in texts])
        # GPU: batch texts of similar length together to limit padding
        lengths = [len(t) for t in texts]
        order = np.argsort(lengths)
        out = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for s in range(0, len(texts), GPU_BATCH):
            idx = order[s:s + GPU_BATCH]
            out[idx] = self._run([texts[i] for i in idx])
        return out


class TorchBgeM3:
    """The original setup: sentence-transformers bge-m3 on CPU."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MODEL_ID, device="cpu")
        self.device = "CPU"
        self.label = "PyTorch CPU (sentence-transformers)"
        _log(f"{self.label} ready.")

    def embed(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=False)


class DenseEmbedder:
    """Drop-in for SentenceTransformer.encode(): str -> (1024,), list -> (n, 1024)."""

    def __init__(self, requested: str = EMBED_DEVICE):
        order = FALLBACK_ORDER.get(requested)
        if order is None:
            _log(f"Unknown EMBED_DEVICE='{requested}', using NPU (valid: NPU, GPU, CPU).")
            order = FALLBACK_ORDER["NPU"]
        self.requested = requested
        self._order = order
        self._backend = None
        self._load(order)

    def _load(self, devices: List[str]):
        for device in devices:
            try:
                self._backend = TorchBgeM3() if device == "CPU" else OpenVinoBgeM3(device)
                self._order = devices[devices.index(device):]
                return
            except Exception as e:
                _log(f"Could not use {device}: {type(e).__name__}: {str(e)[:200]}")
        raise RuntimeError("No device could load bge-m3.")

    @property
    def device(self) -> str:
        return self._backend.device

    @property
    def label(self) -> str:
        return self._backend.label

    def encode(self, texts: Union[str, List[str]], normalize_embeddings: bool = True, **_ignored) -> np.ndarray:
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        if not batch:
            return np.zeros((0, DIMENSIONS), dtype=np.float32)
        try:
            vecs = self._backend.embed(batch)
        except Exception as e:
            # A device failing mid-run (driver error, etc.): move to the next one.
            if len(self._order) < 2:
                raise
            _log(f"{self.device} failed while embedding ({type(e).__name__}: {str(e)[:200]}); "
                 f"switching to {self._order[1]}.")
            self._load(self._order[1:])
            vecs = self._backend.embed(batch)
        if normalize_embeddings:
            vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
        return vecs[0] if single else vecs


_EMBEDDER: Optional[DenseEmbedder] = None
_EMBEDDER_LOCK = threading.Lock()


def get_dense_embedder() -> DenseEmbedder:
    """The shared bge-m3 embedder (loaded once per process)."""
    global _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is None:
            _EMBEDDER = DenseEmbedder()
        return _EMBEDDER
