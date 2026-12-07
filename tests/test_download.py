"""The model downloader, against a small local stand-in for huggingface.co."""

import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tscbr import core, engines

BIG = os.urandom(900_000)
FILES = {"config.json": b'{"a": 1}', "model.bin": BIG, "vocabulary.txt": b"a\nb\n", "README.md": b"not needed"}


class Hub(BaseHTTPRequestHandler):
    requests: list = []
    fail_after = None  # cut the connection after this many body bytes, once
    corrupt = False

    def log_message(self, *args):
        pass

    def do_GET(self):
        cls = type(self)
        cls.requests.append((self.path, self.headers.get("Range")))
        if self.path == "/api/models/org/repo?blobs=true":
            siblings = []
            for name, data in FILES.items():
                entry = {"rfilename": name, "size": len(data)}
                if name == "model.bin":
                    entry = {"rfilename": name, "size": 134, "lfs": {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
                siblings.append(entry)
            body = json.dumps({"siblings": siblings}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        name = self.path.removeprefix("/org/repo/resolve/main/")
        if name not in FILES:
            self.send_error(404)
            return
        data = FILES[name]
        if cls.corrupt and name == "model.bin":
            data = b"X" + data[1:]
        start = 0
        if self.headers.get("Range"):
            start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
            self.send_response(206)
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.fail_after is not None and name == "model.bin":
            body, cls.fail_after = body[: cls.fail_after], None
        self.wfile.write(body)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Hub.requests, Hub.fail_after, Hub.corrupt = [], None, False
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(engines, "HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("TSCBR_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(engines.time, "sleep", lambda s: None)
    monkeypatch.setattr(engines, "_REPORT_EVERY", 0)
    yield engines.Model("test", "Test model  ·  1 MB", "whisper", "org/repo", engines._WHISPER_FILES)
    server.shutdown()


def test_downloads_only_the_needed_files_once(hub, tmp_path):
    seen = []
    path = engines.ensure_model(hub, lambda stage, fraction, message: seen.append((stage, fraction)), threading.Event())
    assert sorted(os.listdir(path)) == [".complete", "config.json", "model.bin", "vocabulary.txt"]
    assert open(os.path.join(path, "model.bin"), "rb").read() == BIG
    assert seen[-1][0] == "download" and max(f for _, f in seen if f is not None) == 1.0
    count = len(Hub.requests)
    assert engines.ensure_model(hub, lambda *a: None, threading.Event()) == path
    assert len(Hub.requests) == count  # a finished model needs no network at all


def test_continues_a_broken_download(hub):
    Hub.fail_after = 300_000
    path = engines.ensure_model(hub, lambda *a: None, threading.Event())
    assert open(os.path.join(path, "model.bin"), "rb").read() == BIG
    ranges = [r for p, r in Hub.requests if p.endswith("model.bin")]
    assert ranges == [None, "bytes=300000-"]  # second request picked up where the first broke


def test_stop_then_resume_download(hub):
    cancel = threading.Event()

    def report(stage, fraction, message):
        if fraction and fraction > 0.3:
            cancel.set()

    with pytest.raises(core.Cancelled):
        engines.ensure_model(hub, report, cancel)
    folder = os.path.join(engines.models_dir(), "test")
    assert not os.path.exists(os.path.join(folder, ".complete"))
    partial = os.path.getsize(os.path.join(folder, "model.bin.part"))
    assert 0 < partial < len(BIG)
    path = engines.ensure_model(hub, lambda *a: None, threading.Event())
    assert open(os.path.join(path, "model.bin"), "rb").read() == BIG
    assert (f"/org/repo/resolve/main/model.bin", f"bytes={partial}-") in Hub.requests


def test_damaged_or_unreachable_download_is_explained(hub, monkeypatch):
    Hub.corrupt = True
    with pytest.raises(core.TranscribeError, match="damaged in transit"):
        engines.ensure_model(hub, lambda *a: None, threading.Event())
    assert not os.path.exists(os.path.join(engines.models_dir(), "test", ".complete"))
    monkeypatch.setattr(engines, "HF_ENDPOINT", "http://127.0.0.1:9")
    with pytest.raises(core.TranscribeError, match="Could not download"):
        engines.ensure_model(hub, lambda *a: None, threading.Event())
