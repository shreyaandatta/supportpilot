"""Download the embedding model named in app/model_release.json and check its SHA-256.

Uses only the standard library. Run: python scripts/fetch_model.py
A copy in models/release/ is used instead of the download if there is one.
"""

import hashlib
import json
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ("model.onnx", "tokenizer.json")
TRIES = 3


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(url: str, target: Path) -> None:
    for attempt in range(1, TRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as f:
                shutil.copyfileobj(response, f, 1024 * 1024)
            return
        except OSError as e:
            if attempt == TRIES:
                raise SystemExit(f"Could not download {url}: {e}") from e
            print(f"Download failed ({e}). Trying again.")
            time.sleep(5 * attempt)


def main() -> None:
    release = json.loads((ROOT / "app" / "model_release.json").read_text())
    folder = ROOT / release["folder"]
    stamp = folder / "sha256"
    if stamp.is_file() and stamp.read_text().strip() == release["sha256"]:
        print("The embedding model is up to date.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        archive = ROOT / "models" / "release" / release["asset"]
        if not archive.is_file():
            archive = Path(tmp) / release["asset"]
            print(f"Downloading {release['url']}")
            _download(release["url"], archive)
        # Checked before anything reads the contents.
        if (found := _sha256(archive)) != release["sha256"]:
            raise SystemExit(f"Wrong checksum for {release['asset']}: {found}")
        with tarfile.open(archive) as tar:
            for name in FILES:
                tar.extract(name, tmp, filter="data")
        for name in FILES:
            (Path(tmp) / name).replace(folder / name)
    stamp.write_text(release["sha256"] + "\n")
    print(f"The embedding model is in {release['folder']}.")


if __name__ == "__main__":
    main()
