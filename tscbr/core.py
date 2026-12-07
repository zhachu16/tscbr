"""Transcription pipeline: audio extraction, block-wise transcription, resumable output.

The pipeline is engine-agnostic. An engine only has to turn a block of 16 kHz mono
audio into (start, end, text) segments; everything about files, progress and
resuming lives here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Protocol

import numpy as np

SAMPLE_RATE = 16000
# Audio handed to the engine per call; bounds memory use. (The override is for tests.)
BLOCK_SECONDS = int(os.environ.get("TSCBR_BLOCK_SECONDS") or 600)
MARGIN_SECONDS = 2.0  # segments ending this close to a block cut are redone in the next block
STATE_SUFFIX = ".resume.json"
STATE_VERSION = 1
NEWLINE = "\r\n" if os.name == "nt" else "\n"

# report(stage, fraction, message): fraction is 0..1, or None when unknown.
Reporter = Callable[[str, Optional[float], str], None]


class Cancelled(Exception):
    """The user stopped the job. Progress is saved and can be resumed."""


class TranscribeError(Exception):
    """An error whose message is meant to be shown to the user as is."""


class Engine(Protocol):
    detected_language: Optional[str]

    def load(self, report: Reporter, cancel: threading.Event) -> None: ...

    def transcribe(
        self, audio: np.ndarray, language: Optional[str], prompt: Optional[str]
    ) -> Iterator[tuple[float, float, str]]: ...


@dataclass
class Job:
    input: str
    output: str
    model: str
    language: Optional[str] = None  # None = auto-detect
    timestamps: bool = False
    keep_audio: bool = False


# ---------------------------------------------------------------- formatting


def clock(seconds: float) -> str:
    s = int(max(0, seconds))
    h, m, s = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _stamp(seconds: float, sep: str) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d}{sep}{ms % 1000:03d}"


def format_segment(fmt: str, index: int, start: float, end: float, text: str, timestamps: bool) -> str:
    if fmt == "srt":
        return f"{index}\n{_stamp(start, ',')} --> {_stamp(end, ',')}\n{text}\n\n"
    if timestamps:
        return f"[{_stamp(start, '.')[:8]} - {_stamp(end, '.')[:8]}] {text}\n"
    return text + "\n"


def output_format(path: str) -> str:
    return "srt" if path.lower().endswith(".srt") else "txt"


def human_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


# --------------------------------------------------------------- locations


def app_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    path = os.path.join(base, "tscbr")
    os.makedirs(path, exist_ok=True)
    return path


def _cache_dir() -> str:
    path = os.path.join(tempfile.gettempdir(), "tscbr")
    os.makedirs(path, exist_ok=True)
    return path


def _clean_cache(max_age_days: float = 14) -> None:
    """Remove extracted audio left behind by jobs that were never resumed."""
    cutoff = time.time() - max_age_days * 86400
    try:
        for name in os.listdir(_cache_dir()):
            path = os.path.join(_cache_dir(), name)
            # Only ever touch files this program names itself.
            if re.fullmatch(r"[0-9a-f]{16}\.wav(\.part)?", name) and os.path.getmtime(path) < cutoff:
                os.remove(path)
    except OSError:
        pass


# -------------------------------------------------------------- resume state


def input_signature(path: str) -> dict:
    st = os.stat(path)
    return {"name": os.path.basename(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def state_path(output: str) -> str:
    return output + STATE_SUFFIX


def load_state(job: Job) -> Optional[dict]:
    """Return saved progress for this input/output pair, or None if there is none to resume."""
    try:
        with open(state_path(job.output), encoding="utf-8") as f:
            state = json.load(f)
        if state.get("version") != STATE_VERSION or state["input"] != input_signature(job.input):
            return None
        if bool(state["timestamps"]) != bool(job.timestamps):
            return None
        if os.path.getsize(job.output) < state["out_bytes"]:
            return None
        if not 0 <= state["pos"] <= state["total"]:
            return None
        return state
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _replace(src: str, dst: str) -> None:
    # On Windows a virus scanner or indexer can hold the target for a moment.
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _save_state(output: str, state: dict) -> None:
    tmp = state_path(output) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    _replace(tmp, state_path(output))


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


# ---------------------------------------------------------- audio extraction


def audio_cache_path(job_input: str) -> str:
    sig = input_signature(job_input)
    raw = f"{os.path.abspath(job_input)}|{sig['size']}|{sig['mtime']}"
    return os.path.join(_cache_dir(), hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16] + ".wav")


def extract_audio(src: str, dst: str, report: Reporter, cancel: threading.Event) -> None:
    """Decode the first audio track of `src` into a 16 kHz mono 16-bit WAV at `dst`.

    Video streams are skipped at the demuxer, never decoded. The WAV is streamed
    to disk, so memory use does not depend on the length of the recording.
    """
    import av

    tmp = dst + ".part"
    try:
        container = av.open(src, mode="r")
    except Exception as e:
        raise TranscribeError(f"Cannot open this file as audio or video.\n\n{e}") from e
    written = 0
    try:
        with container:
            if not container.streams.audio:
                raise TranscribeError("This file has no audio track.")
            stream = container.streams.audio[0]
            total = float(container.duration) / 1_000_000 if container.duration else 0.0
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            fifo = av.AudioFifo()
            seen = 0.0
            last_report = 0.0

            with wave.open(tmp, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)

                def emit(frame) -> None:
                    nonlocal written
                    for out in resampler.resample(frame):
                        wav.writeframesraw(out.to_ndarray().tobytes())
                        written += out.samples

                frames = iter(container.decode(stream))
                while True:
                    try:
                        frame = next(frames)
                    except StopIteration:
                        break
                    except av.error.InvalidDataError:
                        continue  # skip a corrupt packet, keep going
                    seen += frame.samples / frame.sample_rate
                    frame.pts = None  # timestamps of damaged files are not always monotonic
                    fifo.write(frame)
                    if fifo.samples >= 500_000:
                        emit(fifo.read())
                        if cancel.is_set():
                            raise Cancelled()
                        now = time.monotonic()
                        if now - last_report > 0.1:
                            last_report = now
                            fraction = min(seen / total, 1.0) if total else None
                            report("extract", fraction, f"Extracting audio…  {clock(seen)}")
                if fifo.samples:
                    emit(fifo.read())
                emit(None)  # flush the resampler
    except BaseException:
        _remove(tmp)
        raise
    if written == 0:
        _remove(tmp)
        raise TranscribeError("No audio could be decoded from this file.")
    _replace(tmp, dst)


def _read_block(wav: wave.Wave_read, start: int, count: int) -> np.ndarray:
    wav.setpos(start)
    return np.frombuffer(wav.readframes(count), dtype="<i2").astype(np.float32) / 32768.0


# ------------------------------------------------------------------ the job


def run_job(
    job: Job,
    engine: Engine,
    report: Reporter = lambda stage, fraction, message: None,
    cancel: Optional[threading.Event] = None,
    resume: bool = True,
    max_seconds: Optional[float] = None,
) -> dict:
    """Transcribe job.input into job.output, continuing saved progress when `resume` is set.

    Each finished segment is appended to the output and the position is recorded
    in a sidecar state file, so the job can be stopped (or the machine can lose
    power) at any point and continue later from the last finished segment.
    `max_seconds` stops the job, as if cancelled, once that much audio is done.
    """
    cancel = cancel or threading.Event()
    started = time.monotonic()
    if not os.path.isfile(job.input):
        raise TranscribeError(f"File not found:\n{job.input}")
    fmt = output_format(job.output)
    state = load_state(job) if resume else None

    _clean_cache()
    wav_path = audio_cache_path(job.input)
    if not os.path.isfile(wav_path):
        report("extract", 0.0, "Extracting audio…")
        extract_audio(job.input, wav_path, report, cancel)

    with wave.open(wav_path, "rb") as wav:
        total = wav.getnframes()
        if state and state["total"] != total:
            state = None
        engine.load(report, cancel)
        if cancel.is_set():
            raise Cancelled()

        os.makedirs(os.path.dirname(os.path.abspath(job.output)), exist_ok=True)
        if state:
            out = open(job.output, "r+b")
            out.truncate(state["out_bytes"])  # drop anything written after the last saved point
            out.seek(0, os.SEEK_END)
        else:
            out = open(job.output, "wb")
            state = {
                "version": STATE_VERSION,
                "input": input_signature(job.input),
                "timestamps": bool(job.timestamps),
                "total": total,
                "pos": 0,
                "out_bytes": 0,
                "index": 0,
                "language": None,
                "tail": "",
            }
        state["model"] = job.model
        _save_state(job.output, state)

        run_start = state["pos"]
        block = BLOCK_SECONDS * SAMPLE_RATE
        margin = int(MARGIN_SECONDS * SAMPLE_RATE)

        def progress() -> None:
            done = state["pos"] - run_start
            elapsed = time.monotonic() - started_transcribing
            message = f"Transcribing…  {clock(state['pos'] / SAMPLE_RATE)} / {clock(total / SAMPLE_RATE)}"
            if done > 5 * SAMPLE_RATE and elapsed > 3:
                speed = done / SAMPLE_RATE / elapsed
                message += f"   ·   {speed:.1f}× speed   ·   about {human_duration((total - state['pos']) / SAMPLE_RATE / speed)} left"
            report("transcribe", state["pos"] / total, message)

        def commit(start: int, end: int, text: str) -> None:
            text = " ".join(text.split())
            if text:
                state["index"] += 1
                line = format_segment(fmt, state["index"], start / SAMPLE_RATE, end / SAMPLE_RATE, text, job.timestamps)
                out.write(line.replace("\n", NEWLINE).encode("utf-8"))
                out.flush()
                os.fsync(out.fileno())
                state["out_bytes"] = out.tell()
                state["tail"] = (state["tail"] + " " + text)[-200:].strip()
            state["pos"] = max(state["pos"], end)
            _save_state(job.output, state)
            progress()

        try:
            started_transcribing = time.monotonic()
            progress()
            pos = state["pos"]
            while pos < total:
                count = min(block, total - pos)
                last = pos + count >= total
                audio = _read_block(wav, pos, count)
                language = job.language or state["language"]
                next_pos = None
                for seg_start, seg_end, text in engine.transcribe(audio, language, state["tail"] or None):
                    start = pos + max(0, int(seg_start * SAMPLE_RATE))
                    end = min(pos + int(seg_end * SAMPLE_RATE), total)
                    if not last and end > pos + count - margin and start > pos:
                        # Speech may be cut by the block boundary: redo it in the next block,
                        # which starts where the last finished segment ended.
                        next_pos = state["pos"] if state["pos"] > pos else start
                        break
                    commit(start, end, text)
                    if max_seconds is not None and state["pos"] >= max_seconds * SAMPLE_RATE:
                        cancel.set()
                    if cancel.is_set():
                        raise Cancelled()
                if next_pos is None:
                    next_pos = total if last else max(state["pos"], pos + count - margin)
                if next_pos <= pos:  # never loop on the same audio
                    next_pos = pos + count
                if not language and engine.detected_language:
                    state["language"] = engine.detected_language
                pos = state["pos"] = next_pos
                _save_state(job.output, state)
                progress()
                if cancel.is_set() and pos < total:
                    raise Cancelled()
        finally:
            out.close()

    _remove(state_path(job.output))
    audio_path = None
    if job.keep_audio:
        stem = os.path.splitext(os.path.basename(job.input))[0]
        audio_path = os.path.join(os.path.dirname(os.path.abspath(job.output)), stem + ".wav")
        if os.path.exists(audio_path):  # never overwrite a file we did not make
            audio_path = audio_path[:-4] + ".audio.wav"
        try:
            shutil.move(wav_path, audio_path)
        except OSError:
            audio_path = None
    if audio_path is None:
        _remove(wav_path)
    return {
        "output": job.output,
        "audio": audio_path,
        "duration": total / SAMPLE_RATE,
        "elapsed": time.monotonic() - started,
        "segments": state["index"],
        "language": job.language or state["language"],
    }
