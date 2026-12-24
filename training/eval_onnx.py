"""Compare the ONNX model the app runs with the PyTorch model it was made from.

Needs requirements-dev.txt. Run:
.venv/bin/python training/eval_onnx.py models/e5-supportpilot models/e5-supportpilot-onnx
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from colab_train import evaluate, flatten, handwritten_set, show, suggest  # noqa: E402

from app.embeddings import E5Embedder  # noqa: E402


def pytorch(folder):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(folder, device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def onnx(folder):
    embedder = E5Embedder(folder)
    return lambda texts: np.stack([embedder.encode_one(text) for text in texts])


def main(torch_folder, onnx_folder):
    records = [json.loads(line) for line in (ROOT / "training/data.jsonl").open()]
    hand = json.loads((ROOT / "training/eval_handwritten.json").read_text())
    sets = {"synthetic, held-out domains": flatten(records, "eval"),
            "hand-written (tests/)": handwritten_set(hand)}
    vectors = {}
    for name, encode in (("PyTorch", pytorch(torch_folder)), ("ONNX", onnx(onnx_folder))):
        start = time.time()
        vectors[name] = encode(sets["synthetic, held-out domains"]["passages"])
        results = {label: evaluate(encode, s) for label, s in sets.items()}
        threshold = suggest(results["synthetic, held-out domains"])
        print(f"\n===== {name} ({time.time() - start:.0f}s): suggested MIN_SIMILARITY={threshold} =====")
        for label, result in results.items():
            show(label, result, threshold)
            print("  lowest answerable:", " ".join(f"{x:.3f}" for x in sorted(result["answerable"])[:4]))
    same = (vectors["PyTorch"] * vectors["ONNX"]).sum(1)
    print(f"\ncosine between the two models: mean {same.mean():.4f}, lowest {same.min():.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
