FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /work/evaluation
COPY evaluation/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY evaluation /work/evaluation
COPY loadtest /work/loadtest
CMD ["python", "run_eval.py", "--help"]
