"""Speech-to-text engines and their models.

Two independent engines are offered so that one can stand in for the other:

* Whisper, run by faster-whisper (CTranslate2).
* NVIDIA Parakeet, run by onnx-asr (ONNX Runtime).

Models are downloaded from Hugging Face on first use and then used offline.
"""

from __future__ import annotations

import fnmatch
import hashlib
import http.client
import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from . import __version__
from .core import SAMPLE_RATE, Cancelled, Reporter, TranscribeError, _remove, _replace, app_dir

log = logging.getLogger("tscbr")

HF_ENDPOINT = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")

_WHISPER_FILES = ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*")
_PARAKEET_FILES = (
    "config.json",
    "vocab.txt",
    "encoder-model?int8.onnx",
    "encoder-model?int8.onnx?data",
    "decoder_joint-model?int8.onnx",
    "decoder_joint-model?int8.onnx?data",
)


@dataclass(frozen=True)
class Model:
    key: str
    label: str
    engine: str  # "whisper" or "parakeet"
    repo: str
    files: tuple[str, ...]


MODELS = (
    Model("tiny", "Whisper tiny  ·  75 MB  ·  fastest, rough", "whisper", "Systran/faster-whisper-tiny", _WHISPER_FILES),
    Model("base", "Whisper base  ·  145 MB  ·  fast", "whisper", "Systran/faster-whisper-base", _WHISPER_FILES),
    Model("small", "Whisper small  ·  485 MB  ·  balanced", "whisper", "Systran/faster-whisper-small", _WHISPER_FILES),
    Model("medium", "Whisper medium  ·  1.5 GB  ·  accurate, slow", "whisper", "Systran/faster-whisper-medium", _WHISPER_FILES),
    Model(
        "large-v3-turbo",
        "Whisper large-v3-turbo  ·  1.6 GB  ·  accurate",
        "whisper",
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        _WHISPER_FILES,
    ),
    Model("large-v3", "Whisper large-v3  ·  3.1 GB  ·  most accurate, slowest", "whisper", "Systran/faster-whisper-large-v3", _WHISPER_FILES),
    Model(
        "parakeet-v3",
        "Parakeet TDT v3  ·  670 MB  ·  backup engine, European languages",
        "parakeet",
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        _PARAKEET_FILES,
    ),
)
DEFAULT_MODEL = "small"
_REPORT_EVERY = 0.1  # seconds between download progress updates
_VAD = Model("silero-vad", "Silero VAD", "vad", "istupakov/silero-vad-onnx", ("silero_vad.onnx",))


def get_model(key: str) -> Model:
    for model in MODELS:
        if model.key == key:
            return model
    raise TranscribeError(f"Unknown model '{key}'. Available: {', '.join(m.key for m in MODELS)}")


def models_dir() -> str:
    """Where models are stored.

    A `models` folder next to the program wins if it exists, which makes a
    portable or offline install possible; otherwise the per-user data folder.
    """
    override = os.environ.get("TSCBR_MODELS_DIR")
    if override:
        return override
    program = sys.executable if getattr(sys, "frozen", False) else sys.argv[0]
    portable = os.path.join(os.path.dirname(os.path.abspath(program)), "models")
    if os.path.isdir(portable):
        return portable
    return os.path.join(app_dir(), "models")


def _threads() -> int:
    n = os.cpu_count() or 4
    return n if n <= 4 else min(n // 2, 16)  # physical cores, assuming hyper-threading


# ------------------------------------------------------------------ download


def _open(url: str, headers: Optional[dict] = None):
    request = urllib.request.Request(url, headers={"User-Agent": f"tscbr/{__version__}", **(headers or {})})
    return urllib.request.urlopen(request, timeout=30)


def _wanted_files(model: Model) -> list[dict]:
    with _open(f"{HF_ENDPOINT}/api/models/{model.repo}?blobs=true") as response:
        info = json.load(response)
    files = []
    for item in info.get("siblings", []):
        name = item["rfilename"]
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in model.files):
            lfs = item.get("lfs") or {}
            files.append({"name": name, "size": lfs.get("size") or item.get("size") or 0, "sha256": lfs.get("sha256")})
    if not files:
        raise TranscribeError(f"No model files found in {model.repo}.")
    return files


def _download_file(url: str, dest: str, size: int, on_bytes, cancel: threading.Event) -> None:
    """Download `url` to `dest`, continuing a partial download if one exists."""
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        _remove(part)
        have = 0
    on_bytes(have)
    if have < size or not os.path.exists(part):
        try:
            response = _open(url, {"Range": f"bytes={have}-"} if have else None)
        except urllib.error.HTTPError as e:
            if e.code != 416:  # 416: nothing left to fetch
                raise
            response = None
        if response is not None:
            with response:
                if have and response.status != 206:  # server ignored the range: start over
                    on_bytes(-have)
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        if cancel.is_set():
                            raise Cancelled()
                        chunk = response.read(262144)
                        if not chunk:
                            break
                        f.write(chunk)
                        on_bytes(len(chunk))
    if size and os.path.getsize(part) != size:
        raise OSError(f"incomplete download of {os.path.basename(dest)}")
    _replace(part, dest)


def _sha256(path: str, cancel: threading.Event) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            if cancel.is_set():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model: Model, report: Reporter, cancel: threading.Event) -> str:
    """Return the local folder of `model`, downloading it first if needed."""
    dest = os.path.join(models_dir(), model.key)
    marker = os.path.join(dest, ".complete")
    if os.path.exists(marker):
        return dest
    name = model.label.split("  ")[0]
    report("download", None, f"Preparing to download {name}…")
    try:
        os.makedirs(dest, exist_ok=True)
        files = _wanted_files(model)
        total = sum(f["size"] for f in files) or 1
        done = 0
        last = 0.0

        def on_bytes(n: int) -> None:
            nonlocal done, last
            done += n
            now = time.monotonic()
            if now - last >= _REPORT_EVERY or done >= total:
                last = now
                report("download", min(done / total, 1.0), f"Downloading {name} (once)…  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB")

        for f in files:
            target = os.path.join(dest, f["name"].replace("/", os.sep))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.exists(target) and os.path.getsize(target) == f["size"]:
                on_bytes(f["size"])
                continue
            url = f"{HF_ENDPOINT}/{model.repo}/resolve/main/{urllib.parse.quote(f['name'])}"
            for attempt in range(4):
                before = done
                try:
                    _download_file(url, target, f["size"], on_bytes, cancel)
                    break
                except (OSError, http.client.HTTPException) as e:  # network trouble: resume from the partial file
                    log.warning("download of %s failed (attempt %d): %s", f["name"], attempt + 1, e)
                    refused = isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429
                    if attempt == 3 or refused:
                        raise
                    done = before
                    time.sleep(2 * (attempt + 1))
            if f["sha256"]:
                report("download", None, f"Checking {name}…")
                if _sha256(target, cancel) != f["sha256"]:
                    _remove(target)
                    raise OSError(f"{f['name']} was damaged in transit")
    except Cancelled:
        raise
    except TranscribeError:
        raise
    except Exception as e:
        log.exception("model download failed")
        raise TranscribeError(
            f"Could not download the {name} model.\n\n{e}\n\n"
            "The model is downloaded once from huggingface.co and then kept on this computer. "
            "Check the internet connection and press Start again; the download continues where it stopped."
        ) from e
    with open(marker, "w") as f:
        f.write(model.repo)
    return dest


# ------------------------------------------------------------------- engines


class WhisperEngine:
    """Whisper through faster-whisper, on CPU with 8-bit weights."""

    def __init__(self, model: Model):
        self.model = model
        self.detected_language: Optional[str] = None
        self._whisper = None

    def load(self, report: Reporter, cancel: threading.Event) -> None:
        if self._whisper is not None:
            return
        path = ensure_model(self.model, report, cancel)
        report("load", None, "Loading model…")
        from faster_whisper import WhisperModel

        self._whisper = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=_threads(), local_files_only=True)

    def transcribe(self, audio: np.ndarray, language: Optional[str]) -> Iterator[tuple[float, float, str]]:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self.detected_language = None
        if not get_speech_timestamps(audio, VadOptions()):
            return  # nothing but silence or noise in this block
        segments, info = self._whisper.transcribe(audio, language=language, vad_filter=True)
        # Only trust auto-detection when it had real speech to listen to.
        if not language and info.duration_after_vad >= 5 and info.language_probability >= 0.5:
            self.detected_language = info.language
        for segment in segments:
            yield segment.start, segment.end, segment.text


class ParakeetEngine:
    """NVIDIA Parakeet through onnx-asr, with Silero VAD cutting the audio into utterances."""

    def __init__(self, model: Model):
        self.model = model
        self.detected_language: Optional[str] = None
        self._recognizer = None

    def load(self, report: Reporter, cancel: threading.Event) -> None:
        if self._recognizer is not None:
            return
        path = ensure_model(self.model, report, cancel)
        vad_path = ensure_model(_VAD, report, cancel)
        report("load", None, "Loading model…")
        import onnx_asr

        providers = ["CPUExecutionProvider"]
        asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path, quantization="int8", providers=providers)
        vad = onnx_asr.load_vad("silero", vad_path, providers=providers)
        # Cut at pauses of 0.4 s or more: short enough to follow sentences, long enough
        # not to split at every comma (each piece is punctuated as if it were a sentence).
        self._recognizer = asr.with_vad(vad, batch_size=4, min_silence_duration_ms=400)

    def transcribe(self, audio: np.ndarray, language: Optional[str]) -> Iterator[tuple[float, float, str]]:
        # Parakeet v3 detects the language itself; `language` does not apply.
        for segment in self._recognizer.recognize(audio, sample_rate=SAMPLE_RATE):
            yield segment.start, segment.end, segment.text


def create_engine(key: str):
    model = get_model(key)
    return WhisperEngine(model) if model.engine == "whisper" else ParakeetEngine(model)
