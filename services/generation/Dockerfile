FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 SERVICE_NAME=generation
WORKDIR /srv

COPY generation/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY common/ragcommon /srv/ragcommon
COPY generation/app /srv/app

RUN useradd -r -u 10001 app && mkdir -p /data/uploads && chown -R app /srv /data
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5   CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--timeout-graceful-shutdown", "10"]
