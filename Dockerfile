# DocuMind in a container:
#
#     docker build -t documind .
#     docker run -p 127.0.0.1:8501:8501 documind
#
# Then open http://localhost:8501. To answer questions, Ollama must run on the same
# computer. The container finds it as host.docker.internal. On Linux, add
#     --add-host=host.docker.internal:host-gateway
# to docker run, and start Ollama with OLLAMA_HOST=0.0.0.0.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-hin tesseract-ocr-tel \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home documind
WORKDIR /home/documind/app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=documind . .
USER documind
# The trained models, and the small model that searches in documents
RUN if [ -f models.json ]; then python -m pipeline.get_models; fi \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

ENV OLLAMA_URL=http://host.docker.internal:11434 HF_HUB_OFFLINE=1
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.headless=true"]
