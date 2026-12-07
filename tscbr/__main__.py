"""Entry point: opens the window, or runs headless with --cli."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import traceback

from . import __version__


def _fix_streams() -> None:
    # A windowed .exe has no console: stdout/stderr are None and any library
    # that writes to them would crash.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def _setup_logging(extra_file: str | None) -> None:
    from .core import app_dir

    handlers: list[logging.Handler] = []
    try:
        path = os.path.join(app_dir(), "tscbr.log")
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            os.remove(path)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    except OSError:
        pass
    if extra_file:
        handlers.append(logging.FileHandler(extra_file, encoding="utf-8"))
    handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)


def _cli(args) -> int:
    from . import core, engines

    log = logging.getLogger("tscbr")
    if not args.input:
        log.error("--cli needs an input file")
        return 1
    output = args.output or os.path.join(os.path.dirname(os.path.abspath(args.input)), "output.txt")
    language = None if args.language.lower() in ("", "auto") else args.language.lower()
    job = core.Job(os.path.abspath(args.input), os.path.abspath(output), args.model, language, args.timestamps, args.keep_audio)
    last = [None, -1.0]

    def report(stage, fraction, message):
        step = -1.0 if fraction is None else int(fraction * 20) / 20
        if (stage, step) != tuple(last):
            last[:] = [stage, step]
            log.info("%s", message)

    try:
        engine = engines.create_engine(job.model)
        if not args.restart and core.load_state(job):
            log.info("resuming saved progress")
        result = core.run_job(job, engine, report, threading.Event(), resume=not args.restart, max_seconds=args.max_seconds)
    except core.Cancelled:
        log.info("stopped; progress saved in %s", core.state_path(job.output))
        return 3
    except KeyboardInterrupt:
        log.info("interrupted; progress saved in %s", core.state_path(job.output))
        return 130
    except core.TranscribeError as e:
        log.error("%s", e)
        return 1
    log.info(
        "done: %d lines, %s of audio in %s, language %s -> %s",
        result["segments"], core.clock(result["duration"]), core.human_duration(result["elapsed"]),
        result["language"] or "auto", result["output"],
    )
    return 0


def _selftest(args) -> int:
    """Check that everything a packaged build needs is really inside it."""
    log = logging.getLogger("tscbr")
    import av
    import ctranslate2
    import faster_whisper
    import numpy
    import onnx_asr
    import onnxruntime
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from onnx_asr.preprocessors.numpy_preprocessor import NemoPreprocessorNumpy

    from . import engines, gui

    log.info(
        "python %s, numpy %s, av %s, ctranslate2 %s, faster-whisper %s, onnxruntime %s",
        sys.version.split()[0], numpy.__version__, av.__version__, ctranslate2.__version__,
        faster_whisper.__version__, onnxruntime.__version__,
    )
    silence = numpy.zeros(16000 * 3, dtype=numpy.float32)
    assert get_speech_timestamps(silence, VadOptions()) == []  # the bundled VAD model loads and runs
    NemoPreprocessorNumpy("nemo128")  # onnx-asr's data files are present
    assert onnx_asr.load_model and engines.create_engine("parakeet-v3") and engines.create_engine("small")
    app = gui.create(args.input)
    app.root.update()
    log.info("window %dx%d, drag and drop %s", app.root.winfo_width(), app.root.winfo_height(), "on" if app.dnd else "OFF")
    ok = app.dnd
    if args.hold:
        app.root.after(int(args.hold * 1000), app.root.destroy)
        app.root.mainloop()
    else:
        app.root.destroy()
    log.info("selftest %s", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    _fix_streams()
    from .engines import DEFAULT_MODEL, MODELS

    parser = argparse.ArgumentParser(prog="tscbr", description="Local video/audio transcriber.")
    parser.add_argument("input", nargs="?", help="video or audio file")
    parser.add_argument("--cli", action="store_true", help="transcribe without opening the window")
    parser.add_argument("-o", "--output", help="transcript path (.txt or .srt); default: output.txt next to the input")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=[m.key for m in MODELS])
    parser.add_argument("--language", default="auto", help="language code such as en or it; default: auto")
    parser.add_argument("--timestamps", action="store_true", help="prefix each line with its time range")
    parser.add_argument("--keep-audio", action="store_true", help="keep the extracted audio as a .wav next to the output")
    parser.add_argument("--restart", action="store_true", help="ignore saved progress and start again")
    parser.add_argument("--log", help="also write messages to this file")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--max-seconds", type=float, help=argparse.SUPPRESS)  # for tests: stop early
    parser.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hold", type=float, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    _setup_logging(args.log)
    try:
        if args.selftest:
            return _selftest(args)
        if args.cli:
            return _cli(args)
        from . import gui

        gui.run(args.input)
        return 0
    except Exception:
        logging.getLogger("tscbr").error("fatal error\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
