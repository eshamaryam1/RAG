FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models SERVICE_NAME=embedding
WORKDIR /srv

COPY embedding/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY embedding/download_models.py /tmp/download_models.py
RUN python /tmp/download_models.py

COPY common/ragcommon /srv/ragcommon
COPY embedding/app /srv/app

RUN useradd -r -u 10001 app && chown -R app /srv /models
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/ready',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
