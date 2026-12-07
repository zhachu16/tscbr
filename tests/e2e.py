"""End-to-end check of a built tscbr program, with real models and real speech.

Usage: python tests/e2e.py <tscbr executable> <speech recording> <work folder>

The recording must be tests/speech.txt read aloud. Checks a full transcription,
an interrupted one that is then resumed, short blocks, the backup engine, and
finishing with a different engine than the one that started. All checks run;
the problems found are listed at the end.
"""

import difflib
import os
import re
import subprocess
import sys
import time

exe, media, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
WHISPER = "small"  # the program's default model
KEYWORDS = ("elephant", "volcano", "telescope")  # start, middle and end of the recording
problems = []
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
    check(code == expect, f"{name}: expected exit code {expect}, got {code}")


def check(ok, problem):
    if not ok:
        problems.append(problem)
        print(f"PROBLEM: {problem}", flush=True)


def text_of(path):
    if not os.path.exists(path):
        check(False, f"{os.path.basename(path)} was not written")
        return ""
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
        check(got.count(word) == 1, f"{name}: '{word}' appears {got.count(word)} times, expected exactly once")
    matched = sum(block.size for block in difflib.SequenceMatcher(None, SCRIPT, got, autojunk=False).get_matching_blocks())
    missing, extra = len(SCRIPT) - matched, len(got) - matched
    print(f"{name}: {missing} of {len(SCRIPT)} script words missing, {extra} words not in the script", flush=True)
    check(missing <= allowed and extra <= allowed, f"{name}: transcript differs from the script ({missing} missing, {extra} extra)")


def check_same_words(text, reference, name):
    """Stopping, resuming and block cuts must not lose or repeat words.

    A model may hear a word differently when it starts listening at another
    point, so up to two one-for-one substitutions are accepted; words that
    vanish or appear are not.
    """
    got, want = spoken(text), spoken(reference)
    changes = [
        (tag, want[a:b], got[c:d])
        for tag, a, b, c, d in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes()
        if tag != "equal"
    ]
    print(f"{name}: differences from the uninterrupted transcript: {changes}", flush=True)
    lost_or_added = [change for change in changes if len(change[1]) != len(change[2])]
    substituted = sum(len(change[1]) for change in changes if len(change[1]) == len(change[2]))
    check(not lost_or_added, f"{name}: words lost or added compared with the uninterrupted transcript: {lost_or_added}")
    check(substituted <= 2, f"{name}: {substituted} words differ from the uninterrupted transcript")


# 1. Straight through, from a video file, Whisper with language auto-detection.
full = os.path.join(work, "full.txt")
run("full", "-o", full, "--model", WHISPER)
full_text = text_of(full)
check_complete(full_text, "full")
check(not os.path.exists(full + ".resume.json"), "full: resume file left behind")

# 2. Stopped part-way, then resumed; subtitles this time.
part = os.path.join(work, "resumed.srt")
run("interrupted", "-o", part, "--model", WHISPER, "--max-seconds", "30", expect=3)
check(os.path.exists(part + ".resume.json"), "interrupted: no saved progress")
partial = spoken(text_of(part))
check("elephant" in partial and "telescope" not in partial, "interrupted: did not stop part-way")
run("resumed", "-o", part, "--model", WHISPER)
resumed = text_of(part)
check_complete(resumed, "resumed")
check_same_words(resumed, full_text, "resumed")
check(not os.path.exists(part + ".resume.json"), "resumed: saved progress was not cleared after finishing")
numbers = [int(n) for n in re.findall(r"^(\d+)\r?$", resumed, re.MULTILINE)]
check(numbers == list(range(1, len(numbers) + 1)), f"resumed: subtitle numbering is broken: {numbers}")

# 3. Short blocks, so the recording is cut mid-speech: nothing lost or doubled at the cuts.
blocks = os.path.join(work, "blocks.txt")
run("blocks", "-o", blocks, "--model", WHISPER, "--timestamps", env={"TSCBR_BLOCK_SECONDS": "35"})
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
run("mixed-start", "-o", mixed, "--model", WHISPER, "--max-seconds", "30", expect=3)
run("mixed-finish", "-o", mixed, "--model", "parakeet-v3")
check_complete(text_of(mixed), "mixed", allowed=8)

if problems:
    print(f"\nEND-TO-END CHECKS FAILED ({len(problems)}):\n  " + "\n  ".join(problems), flush=True)
    sys.exit(1)
print("\nEND-TO-END CHECKS PASSED", flush=True)
