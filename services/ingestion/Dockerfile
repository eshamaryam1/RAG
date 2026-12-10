FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 SERVICE_NAME=ingestion \
    TOKENIZER_PATH=/models/tokenizer.json
WORKDIR /srv

# Tesseract for scanned (image-only) policy wordings.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY ingestion/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Bake the embedding model's tokenizer so chunk sizes are measured in the embedder's tokens.
RUN mkdir -p /models && python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('BAAI/bge-small-en-v1.5').save('/models/tokenizer.json')"

COPY common/ragcommon /srv/ragcommon
COPY ingestion/app /srv/app

RUN useradd -r -u 10001 app && mkdir -p /data/cache /data/uploads && chown -R app /srv /data /models
USER app
EXPOSE 9100
HEALTHCHECK --interval=20s --timeout=10s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:9100/metrics',timeout=8).status==200 else 1)"
CMD ["python", "-m", "app.worker"]
