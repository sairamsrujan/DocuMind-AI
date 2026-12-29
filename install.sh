#!/bin/bash
# Sets up DocuMind on a Mac or on Linux. Safe to run again: what is there is kept.
#
#     bash install.sh
set -e
cd "$(dirname "$0")"

say() { printf "\n\033[1m%s\033[0m\n" "$1"; }

python=""
for name in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$name" > /dev/null && "$name" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    python="$name"
    break
  fi
done
if [ -z "$python" ]; then
  echo "Python 3.10 or newer is needed. Get it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

if ! command -v tesseract > /dev/null; then
  echo "Tesseract, which reads scans, is missing. Install it and run this again:"
  if [ "$(uname)" = "Darwin" ]; then
    echo "    brew install tesseract"
  else
    echo "    sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tel"
  fi
  exit 1
fi

say "1 of 3: Python packages (about 2 GB the first time)"
[ -d venv ] || "$python" -m venv venv
venv/bin/python -m pip install --quiet -r requirements.txt

say "2 of 3: Trained models"
venv/bin/python -m pipeline.get_models || echo "DocuMind works without them, but can't sort documents by type."

say "3 of 3: The model that answers questions"
mode="$(venv/bin/python -c 'import yaml; from pipeline.computer import find_mode; print(find_mode(yaml.safe_load(open("config.yaml"))))')"
if [ "$mode" = "better" ]; then model="qwen2.5:7b"; size="4.7 GB"; else model="qwen2:1.5b"; size="1 GB"; fi
if ! command -v ollama > /dev/null; then
  echo "To ask questions about documents, install Ollama from https://ollama.com/download"
  echo "Then get a model that fits this computer ($size):   ollama pull $model"
elif ! ollama list 2> /dev/null | grep -q "^$model"; then
  echo "To ask questions about documents, get a model that fits this computer ($size):   ollama pull $model"
fi

say "Done. Start DocuMind with:   bash start.sh"
