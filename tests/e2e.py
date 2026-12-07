"""End-to-end check of a built tscbr program, with real models and real speech.

Usage: python tests/e2e.py <tscbr executable> <speech recording> <work folder>

The recording must be tests/speech.txt read aloud. Checks a full transcription,
an interrupted one that is then resumed, small blocks, and the backup engine.
"""

import os
import re
import subprocess
import sys
import time

exe, media, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
KEYWORDS = ("elephant", "volcano", "telescope")  # start, middle and end of the recording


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


def check_complete(text, name):
    for word in KEYWORDS:
        count = len(re.findall(word, text, re.IGNORECASE))
        assert count == 1, f"{name}: '{word}' appears {count} times, expected exactly once"


# 1. Straight through, from a video file, Whisper with language auto-detection.
full = os.path.join(work, "full.txt")
run("full", "-o", full, "--model", "tiny")
full_text = text_of(full)
check_complete(full_text, "full")
assert not os.path.exists(full + ".resume.json")
words = len(full_text.split())
assert words > 150, f"only {words} words transcribed"

# 2. Stopped part-way, then resumed; subtitles this time.
part = os.path.join(work, "resumed.srt")
run("interrupted", "-o", part, "--model", "tiny", "--max-seconds", "30", expect=3)
assert os.path.exists(part + ".resume.json"), "no saved progress after the interruption"
partial = text_of(part)
assert re.search("elephant", partial, re.IGNORECASE) and not re.search("telescope", partial, re.IGNORECASE)
run("resumed", "-o", part, "--model", "tiny")
resumed = text_of(part)
check_complete(resumed, "resumed")
assert not os.path.exists(part + ".resume.json"), "saved progress was not cleared after finishing"
numbers = [int(n) for n in re.findall(r"^(\d+)\r?$", resumed, re.MULTILINE)]
assert numbers == list(range(1, len(numbers) + 1)), f"subtitle numbering is broken: {numbers}"
spoken = len(re.sub(r"^\d+\r?$|^\d\d:.*$", "", resumed, flags=re.MULTILINE).split())
assert abs(spoken - words) <= 0.15 * words, f"resumed transcript has {spoken} words, uninterrupted one {words}"

# 3. Small blocks, so the recording is cut several times: nothing lost or doubled at the cuts.
blocks = os.path.join(work, "blocks.txt")
run("blocks", "-o", blocks, "--model", "tiny", "--timestamps", env={"TSCBR_BLOCK_SECONDS": "25"})
blocks_text = text_of(blocks)
check_complete(blocks_text, "blocks")
spoken = len(re.sub(r"\[[^\]]*\]", "", blocks_text).split())
assert abs(spoken - words) <= 0.15 * words, f"block-wise transcript has {spoken} words, single-block one {words}"

# 4. The backup engine.
backup = os.path.join(work, "parakeet.txt")
run("parakeet", "-o", backup, "--model", "parakeet-v3")
check_complete(text_of(backup), "parakeet")

print("\nEND-TO-END CHECKS PASSED", flush=True)
