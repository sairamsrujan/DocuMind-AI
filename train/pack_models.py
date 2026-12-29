"""
Pack the trained models, so they can be published.

    python train/pack_models.py --out ~/Desktop/documind_models

Makes one ZIP file for each model that config.yaml names, and models.json with their
sizes and fingerprints. The numbers are stored with half the digits. That halves the
size, and the results stay the same. Nothing is uploaded.
"""

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.get_models import fingerprint

ADDRESS = "https://github.com/sairamsrujan/DocuMind-AI/releases/download/models-v1"
# Notes from the training, not needed to use the model
LEFT_OUT = {"history.csv", "training_history.csv", "looks.pt", "resume.pt"}


def main_file(folder: Path) -> str:
    """The file that holds what a model has learned. "" if there is none."""
    return next((name for name in ("model.safetensors", "meaning.json") if (folder / name).exists()), "")


def pack(folder: Path, out: Path) -> dict:
    """Pack one model. Returns its line for models.json."""
    archive, main = out / f"{folder.name}.zip", main_file(folder)
    with tempfile.TemporaryDirectory() as temporary, zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as packed:
        if main == "model.safetensors":
            weights = {name: value.half() if value.is_floating_point() else value
                       for name, value in load_file(folder / main).items()}
            small = Path(temporary) / main
            save_file(weights, small, metadata={"format": "pt"})
            packed.write(small, main)
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.name not in LEFT_OUT | {"model.safetensors"} and not path.name.startswith("."):
                packed.write(path, path.name)
    return {"name": folder.name, "main": main, "file": archive.name, "bytes": archive.stat().st_size, "sha256": fingerprint(archive)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the folder for the ZIP files")
    out = Path(os.path.expanduser(parser.parse_args().out))
    out.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["model"]
    folders = [ROOT / settings[key] for key in settings if key.endswith("_path") and settings[key]]
    models = [pack(folder, out) for folder in folders if main_file(folder)]
    (out / "models.json").write_text(json.dumps({"address": ADDRESS, "models": models}, indent=2) + "\n", encoding="utf-8")
    for model in models:
        print(f"{model['file']}: {model['bytes'] / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
