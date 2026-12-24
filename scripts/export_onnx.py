"""Convert a fine-tuned sentence-transformers folder to the small ONNX model the app runs.

Needs requirements-dev.txt. Run:
.venv/bin/python scripts/export_onnx.py models/e5-supportpilot models/e5-supportpilot-onnx
Then package it for the GitHub release:
.venv/bin/python scripts/export_onnx.py --pack models/e5-supportpilot-onnx
"""

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "app" / "model_release.json"
FILES = ("model.onnx", "tokenizer.json")


def export(source: Path, target: Path) -> None:
    import torch
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    from transformers import AutoModel

    class MeanPooled(torch.nn.Module):
        """Mean over the real tokens, then unit length: what sentence-transformers does."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return torch.nn.functional.normalize(pooled, dim=-1)

    model = MeanPooled(
        AutoModel.from_pretrained(source, add_pooling_layer=False, attn_implementation="eager")
    ).eval()
    ids = torch.randint(5, 1000, (2, 16))
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        full = Path(tmp) / "full.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (ids, torch.ones_like(ids)),
                str(full),
                input_names=["input_ids", "attention_mask"],
                output_names=["embedding"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "tokens"},
                    "attention_mask": {0: "batch", 1: "tokens"},
                    "embedding": {0: "batch"},
                },
                opset_version=18,
                dynamo=False,
            )
        del model
        # The token table (250,000 rows) in 4 bits and the layers in 8, in small blocks
        # that each have their own scale. Plain dynamic int8 is as fast, but larger, and
        # it cost 3 points of Hinglish recall@1.
        for ops, bits, block, before, after in (
            ("Gather", 4, 32, full, Path(tmp) / "partly.onnx"),
            ("MatMul", 8, 128, Path(tmp) / "partly.onnx", target / "model.onnx"),
        ):
            quantizer = MatMulNBitsQuantizer(
                str(before),
                bits=bits,
                block_size=block,
                is_symmetric=True,
                accuracy_level=4,
                op_types_to_quantize=(ops,),
            )
            quantizer.process()
            quantizer.model.save_model_to_file(str(after))
            before.unlink()
    shutil.copy(source / "tokenizer.json", target / "tokenizer.json")


def pack(folder: Path) -> None:
    """Write the release asset and record its checksum, which the build verifies."""
    release = json.loads(RELEASE.read_text())
    asset = ROOT / "models" / "release" / release["asset"]
    asset.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(asset, "w:gz", compresslevel=6) as tar:
        for name in FILES:
            tar.add(folder / name, arcname=name)
    with asset.open("rb") as f:
        release["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    RELEASE.write_text(json.dumps(release, indent=2) + "\n")
    print(f"{asset} ({asset.stat().st_size / 1e6:.0f} MB)\nsha256 {release['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    if args.pack:
        pack(args.folders[0])
    elif len(args.folders) == 2:
        export(*args.folders)
    else:
        sys.exit("Give the source and the target folder.")
