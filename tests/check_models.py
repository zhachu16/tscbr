"""Check that every model offered in the program can be found on Hugging Face (needs internet).

Usage: python tests/check_models.py
"""

import fnmatch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tscbr import engines  # noqa: E402

NEEDED = {
    "whisper": ["config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
    "parakeet": ["config.json", "vocab.txt", "encoder-model?int8.onnx", "decoder_joint-model?int8.onnx"],
    "vad": ["silero_vad.onnx"],
}

ok = True
for model in (*engines.MODELS, engines._VAD):
    files = engines._wanted_files(model)
    names = [f["name"] for f in files]
    missing = [pattern for pattern in NEEDED[model.engine] if not fnmatch.filter(names, pattern)]
    empty = [f["name"] for f in files if not f["size"]]
    print(f"{model.key:15} {sum(f['size'] for f in files) / 1e6:7.0f} MB  {model.repo}: {', '.join(names)}")
    if missing or empty:
        ok = False
        print(f"    PROBLEM: missing {missing}, without size {empty}")
sys.exit(0 if ok else 1)
