import json
import os
import threading
import wave

import numpy as np
import pytest

from tscbr import core

SR = core.SAMPLE_RATE


def make_words(seconds: float, seed: int = 1):
    """A fake recording: word k is a constant level (k+1)/1000, pauses are zero."""
    rng = np.random.default_rng(seed)
    audio = np.zeros(int(seconds * SR), dtype=np.float32)
    words, t, k = [], 0.5, 0
    while True:
        length = float(rng.uniform(0.4, 6.0))
        if t + length > seconds - 1:
            break
        a, b = int(t * SR), int((t + length) * SR)
        audio[a:b] = (k + 1) / 1000
        words.append((a, b, f"w{k}"))
        t += length + float(rng.uniform(0.05, 3.0))
        k += 1
    return audio, words


class FakeEngine:
    """Finds the 'words' of make_words. A word cut by the end of a block comes out wrong, as with a real model."""

    detected_language = None

    def __init__(self):
        self.calls = 0
        self.loaded = False

    def load(self, report, cancel):
        self.loaded = True

    def transcribe(self, audio, language):
        self.calls += 1
        level = np.round(audio * 1000).astype(int)
        edges = np.flatnonzero(np.diff(level)) + 1
        for a, b in zip(np.concatenate(([0], edges)), np.concatenate((edges, [len(level)]))):
            if level[a]:
                yield a / SR, b / SR, f"w{level[a] - 1}"


def write_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((audio * 32768).astype("<i2").tobytes())


@pytest.fixture
def recording(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "BLOCK_SECONDS", 20)
    os.makedirs(tmp_path / "cache")
    monkeypatch.setattr(core, "_cache_dir", lambda: str(tmp_path / "cache"))
    audio, words = make_words(100)
    src = tmp_path / "talk.wav"
    write_wav(src, audio)
    return src, words


def expected(words, timestamps=True):
    return "".join(core.format_segment("txt", i + 1, a / SR, b / SR, text, timestamps) for i, (a, b, text) in enumerate(words))


def read(path):
    return open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")


def test_every_word_once_across_block_boundaries(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.txt"
    engine = FakeEngine()
    result = core.run_job(core.Job(str(src), str(out), "fake", timestamps=True), engine)
    assert read(out) == expected(words)
    assert engine.calls >= 5  # the recording really was split into blocks
    assert result["segments"] == len(words)
    assert not os.path.exists(core.state_path(str(out)))
    assert not os.path.exists(core.audio_cache_path(str(src)))  # temporary audio is cleaned up


def test_resume_after_stop_gives_identical_output(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.txt"
    job = core.Job(str(src), str(out), "fake", timestamps=True)
    with pytest.raises(core.Cancelled):
        core.run_job(job, FakeEngine(), max_seconds=33)
    partial = read(out)
    assert partial and expected(words).startswith(partial) and partial != expected(words)
    state = core.load_state(job)
    assert state and 33 * SR <= state["pos"] < 45 * SR

    with open(out, "ab") as f:  # a crash can leave text after the last saved point
        f.write(b"half written li")
    seen = []
    core.run_job(job, FakeEngine(), report=lambda stage, fraction, message: seen.append((stage, fraction)))
    assert read(out) == expected(words)
    assert not os.path.exists(core.state_path(str(out)))
    first = next(f for stage, f in seen if stage == "transcribe")
    assert first > 0.3  # progress continues from where it stopped, not from zero


def test_stop_many_times(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.srt"
    job = core.Job(str(src), str(out), "fake")
    for limit in (10, 25, 26, 60, 61, 90):
        with pytest.raises(core.Cancelled):
            core.run_job(job, FakeEngine(), max_seconds=limit)
    core.run_job(job, FakeEngine())
    assert read(out) == "".join(core.format_segment("srt", i + 1, a / SR, b / SR, t, False) for i, (a, b, t) in enumerate(words))


def test_restart_and_changed_settings_do_not_resume(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.txt"
    job = core.Job(str(src), str(out), "fake", timestamps=True)
    with pytest.raises(core.Cancelled):
        core.run_job(job, FakeEngine(), max_seconds=30)
    assert core.load_state(job)
    assert core.load_state(core.Job(str(src), str(out), "fake", timestamps=False)) is None
    os.utime(src, (1, 1))  # the input changed: saved progress no longer applies
    assert core.load_state(job) is None
    core.run_job(job, FakeEngine(), resume=False)
    assert read(out) == expected(words)


def test_cancel_event_and_resume_with_other_model(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.txt"
    cancel = threading.Event()
    count = [0]

    def report(stage, fraction, message):
        if stage == "transcribe":
            count[0] += 1
            if count[0] == 6:
                cancel.set()

    with pytest.raises(core.Cancelled):
        core.run_job(core.Job(str(src), str(out), "one"), FakeEngine(), report, cancel)
    assert json.load(open(core.state_path(str(out))))["model"] == "one"
    core.run_job(core.Job(str(src), str(out), "two"), FakeEngine())  # switching engines keeps the progress
    assert read(out) == expected(words, timestamps=False)


def test_extracts_audio_from_video_and_keeps_it(tmp_path, monkeypatch):
    from make_video import make_video

    monkeypatch.setattr(core, "_cache_dir", lambda: str(tmp_path / "cache"))
    os.makedirs(tmp_path / "cache")
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(7.5 * SR)) / SR)).astype(np.float32)
    write_wav(tmp_path / "tone.wav", tone)
    video = tmp_path / "clip.mp4"
    make_video(str(tmp_path / "tone.wav"), str(video))

    class Whole(FakeEngine):
        def transcribe(self, audio, language):
            yield 0.0, len(audio) / SR, f"{len(audio) / SR:.1f}s rms={np.sqrt(np.mean(audio ** 2)):.2f}"

    out = tmp_path / "out" / "output.txt"
    stages = []
    result = core.run_job(core.Job(str(video), str(out), "fake", keep_audio=True), Whole(), lambda s, f, m: stages.append(s))
    seconds, rms = read(out).split()
    # 0.15: the fixture's mono-to-stereo upmix costs 3 dB; the tone itself is 0.3 peak.
    assert abs(float(seconds[:-1]) - 7.5) < 0.2 and rms == "rms=0.15"
    assert "extract" in stages
    assert result["audio"] == str(tmp_path / "out" / "clip.wav")
    with wave.open(result["audio"]) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2)


def test_cache_cleanup_only_removes_its_own_old_files(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_cache_dir", lambda: str(tmp_path))
    for name in ("0123456789abcdef.wav", "0123456789abcdef.wav.part", "fresh56789abcdef.wav", "holiday.wav", "fedcba9876543210.wav"):
        (tmp_path / name).write_bytes(b"x")
        if name != "fedcba9876543210.wav":
            os.utime(tmp_path / name, (1, 1))
    core._clean_cache()
    assert sorted(os.listdir(tmp_path)) == ["fedcba9876543210.wav", "fresh56789abcdef.wav", "holiday.wav"]


def test_file_without_audio_is_reported(tmp_path, monkeypatch):
    import av

    monkeypatch.setattr(core, "_cache_dir", lambda: str(tmp_path))
    path = tmp_path / "silent.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=5)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for _ in range(5):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")))
        out.mux(stream.encode(None))
    with pytest.raises(core.TranscribeError, match="no audio track"):
        core.run_job(core.Job(str(path), str(tmp_path / "o.txt"), "fake"), FakeEngine())
    notes = tmp_path / "notes.txt"
    notes.write_text("not media")
    with pytest.raises(core.TranscribeError):
        core.run_job(core.Job(str(notes), str(tmp_path / "o.txt"), "fake"), FakeEngine())


def test_segment_running_past_the_block_end_skips_no_audio(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.txt"
    starts = []

    class Overrun(FakeEngine):  # like a model that pads its last segment beyond the audio it was given
        def transcribe(self, audio, language):
            starts.append(len(audio))
            yield 0.0, len(audio) / SR + 5, "x"

    core.run_job(core.Job(str(src), str(out), "fake", timestamps=True), Overrun())
    assert starts == [20 * SR] * 5  # five back-to-back 20 s blocks, none skipped or shortened
    assert read(out).splitlines()[1] == "[00:00:20 - 00:00:40] x"


def test_detected_language_is_kept_for_the_rest_of_the_file_and_across_resume(recording, tmp_path):
    src, words = recording
    out = tmp_path / "output.txt"
    asked = []

    class Detecting(FakeEngine):
        def transcribe(self, audio, language):
            asked.append(language)
            self.detected_language = None if language else "it"
            yield from super().transcribe(audio, language)

    job = core.Job(str(src), str(out), "fake")
    with pytest.raises(core.Cancelled):
        core.run_job(job, Detecting(), max_seconds=5)
    assert core.load_state(job)["language"] == "it"
    core.run_job(job, Detecting())
    assert asked[0] is None and set(asked[1:]) == {"it"}
    asked.clear()
    core.run_job(core.Job(str(src), str(out), "fake", language="de"), Detecting(), resume=False)
    assert set(asked) == {"de"}  # an explicit choice always wins
