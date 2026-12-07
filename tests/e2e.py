"""End-to-end check of a built tscbr program, with real models and real speech.

Usage: python tests/e2e.py <tscbr executable> <speech recording> <work folder>

The recording must be tests/speech.txt read aloud. Checks a full transcription,
an interrupted one that is then resumed, small blocks, and the backup engine.
"""

import difflib
import os
import re
import subprocess
import sys
import time

exe, media, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
KEYWORDS = ("elephant", "volcano", "telescope")  # start, middle and end of the recording
SAME = {"centre": "center", "ten": "10", "three": "3"}  # spellings a model may fairly choose


def words_of(text):
    return [SAME.get(word, word) for word in re.findall(r"[a-z0-9']+", text.lower())]


SCRIPT = words_of(open(os.path.join(os.path.dirname(__file__), "speech.txt"), encoding="utf-8").read())


def run(name, *args, expect=0, env=None):
    log = os.path.join(work, name + ".log")
    started = time.time()
    code = subprocess.run([exe, "--cli", media, *args, "--log", log], timeout=1800, env={**os.environ, **(env or {})}).returncode
    print(f"\n=== {name}: exit code {code} after {time.time() - started:.0f} s", flush=True)
    if os.path.exists(log):
        print(open(log, encoding="utf-8").read(), flush=True)
    assert code == expect, f"{name}: expected exit code {expect}, got {code}"


def text_of(path):
    text = open(path, encoding="utf-8").read()
    print(f"--- {os.path.basename(path)} ---\n{text}", flush=True)
    return text


def spoken(text):
    """The words of a transcript, without time stamps and subtitle numbers."""
    return words_of(re.sub(r"\[[^\]]*\]|^\d+\r?$|^\d\d:\d\d:.*$", "", text, flags=re.MULTILINE))


def check_complete(text, name, allowed=1):
    """Compare a transcript with the script that was read aloud: nothing dropped, nothing said twice."""
    got = spoken(text)
    for word in KEYWORDS:
        assert got.count(word) == 1, f"{name}: '{word}' appears {got.count(word)} times, expected exactly once"
    matched = sum(block.size for block in difflib.SequenceMatcher(None, SCRIPT, got, autojunk=False).get_matching_blocks())
    missing, extra = len(SCRIPT) - matched, len(got) - matched
    print(f"{name}: {missing} of {len(SCRIPT)} script words missing, {extra} words not in the script", flush=True)
    assert missing <= allowed and extra <= allowed, f"{name}: transcript differs from the script"


def check_same_words(text, reference, name):
    """Stopping, resuming and block cuts must not change a single word of what the same model produces."""
    got, want = spoken(text), spoken(reference)
    changes = [
        f"{tag}: {' '.join(want[a:b])!r} -> {' '.join(got[c:d])!r}"
        for tag, a, b, c, d in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes()
        if tag != "equal"
    ]
    print(f"{name}: {len(changes)} differences from the uninterrupted transcript {changes}", flush=True)
    assert not changes, f"{name}: words differ from the uninterrupted transcript"


# 1. Straight through, from a video file, Whisper with language auto-detection.
full = os.path.join(work, "full.txt")
run("full", "-o", full, "--model", "tiny")
full_text = text_of(full)
check_complete(full_text, "full")
assert not os.path.exists(full + ".resume.json")

# 2. Stopped part-way, then resumed; subtitles this time.
part = os.path.join(work, "resumed.srt")
run("interrupted", "-o", part, "--model", "tiny", "--max-seconds", "30", expect=3)
assert os.path.exists(part + ".resume.json"), "no saved progress after the interruption"
partial = text_of(part)
assert re.search("elephant", partial, re.IGNORECASE) and not re.search("telescope", partial, re.IGNORECASE)
run("resumed", "-o", part, "--model", "tiny")
resumed = text_of(part)
check_complete(resumed, "resumed")
check_same_words(resumed, full_text, "resumed")
assert not os.path.exists(part + ".resume.json"), "saved progress was not cleared after finishing"
numbers = [int(n) for n in re.findall(r"^(\d+)\r?$", resumed, re.MULTILINE)]
assert numbers == list(range(1, len(numbers) + 1)), f"subtitle numbering is broken: {numbers}"

# 3. Short blocks, so the recording is cut mid-speech: nothing lost or doubled at the cuts.
blocks = os.path.join(work, "blocks.txt")
run("blocks", "-o", blocks, "--model", "tiny", "--timestamps", env={"TSCBR_BLOCK_SECONDS": "35"})
blocks_text = text_of(blocks)
check_complete(blocks_text, "blocks")
check_same_words(blocks_text, full_text, "blocks")

# 4. The backup engine, also stopped and resumed. It is a different model, so allow it more slips.
backup = os.path.join(work, "parakeet.txt")
run("parakeet-interrupted", "-o", backup, "--model", "parakeet-v3", "--max-seconds", "30", expect=3)
run("parakeet", "-o", backup, "--model", "parakeet-v3")
check_complete(text_of(backup), "parakeet", allowed=8)

# 5. Started with one engine, finished with the other.
mixed = os.path.join(work, "mixed.txt")
run("mixed-start", "-o", mixed, "--model", "tiny", "--max-seconds", "30", expect=3)
run("mixed-finish", "-o", mixed, "--model", "parakeet-v3")
check_complete(text_of(mixed), "mixed", allowed=8)

print("\nEND-TO-END CHECKS PASSED", flush=True)
