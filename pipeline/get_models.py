"""
DocuMind AI - Get the trained models

    python -m pipeline.get_models

Downloads the models named in models.json from this project's page on GitHub, once.
Every file is checked against its fingerprint, so a broken or changed download is
never used. Models that are there already stay as they are.
"""

import hashlib
import json
import os
import shutil
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "models.json"


def fingerprint(path: Path) -> str:
    """The SHA-256 of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if sys.version_info >= (3, 11) else hashlib.sha256(f.read()).hexdigest()


def secure() -> ssl.SSLContext:
    """Checks that the server is the real one. Python from python.org has no list of its own for that on a Mac."""
    import certifi  # comes with the requests package

    return ssl.create_default_context(cafile=certifi.where())


def unpack(archive: Path, folder: Path):
    """Unpack a model. Only plain files are taken, so nothing can land outside its folder."""
    unfinished = folder.with_name(folder.name + ".unfinished")
    shutil.rmtree(unfinished, ignore_errors=True)
    unfinished.mkdir(parents=True)
    with zipfile.ZipFile(archive) as packed:
        for entry in packed.infolist():
            name = os.path.basename(entry.filename)
            if entry.is_dir() or name != entry.filename or name.startswith("."):
                raise ValueError(f"Unexpected file in {archive.name}: {entry.filename}")
            with packed.open(entry) as source, open(unfinished / name, "wb") as target:
                shutil.copyfileobj(source, target)
    unfinished.rename(folder)


def get_model(model: dict, address: str, root: Path = ROOT) -> bool:
    """Download one model if it isn't there. Returns True if it was downloaded."""
    folder = root / "models" / model["name"]
    if (folder / model["main"]).exists():
        print(f"{model['name']}: already there")
        return False
    if folder.exists():
        raise SystemExit(f"{folder} exists, but has no model in it. Please move it away first.")
    archive = folder.with_name(model["file"] + ".part")
    archive.parent.mkdir(parents=True, exist_ok=True)
    print(f"{model['name']}: downloading {model['bytes'] / 1e6:.1f} MB ...", flush=True)
    try:
        with urllib.request.urlopen(f"{address}/{model['file']}", timeout=60, context=secure()) as source, \
                open(archive, "wb") as target:
            shutil.copyfileobj(source, target)
        if fingerprint(archive) != model["sha256"]:
            raise SystemExit(f"{model['file']} is damaged or was changed, so it is not used. Please try again.")
        unpack(archive, folder)
    except OSError as e:  # no internet, or it was cut off
        raise SystemExit(f"{model['file']} could not be downloaded: {e}\nPlease check the internet and try again.")
    finally:
        archive.unlink(missing_ok=True)
    return True


def main():
    if not LIST.exists():
        raise SystemExit("The trained models are not published yet. Train them with: python train/train_classifier.py")
    published = json.loads(LIST.read_text(encoding="utf-8"))
    for model in published["models"]:
        get_model(model, published["address"])
    print("All models are ready.")


if __name__ == "__main__":
    main()
