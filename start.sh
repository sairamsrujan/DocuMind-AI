#!/bin/bash
# Opens DocuMind in the browser. Stop it with Ctrl+C.
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then
  echo "DocuMind is not installed yet. Run this first:   bash install.sh"
  exit 1
fi
if command -v ollama > /dev/null && ! curl -s --max-time 2 http://localhost:11434 > /dev/null; then
  ollama serve > /dev/null 2>&1 &
  trap "kill $!" EXIT  # it was started here, so it is also stopped here
fi
venv/bin/python -m streamlit run app/app.py
