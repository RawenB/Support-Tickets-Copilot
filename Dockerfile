# Support Copilot images, one Dockerfile with two targets:
#
#   serve     (default) Streamlit app or REST API. Models and data are DVC artifacts mounted
#             at run time (see docker-compose.yml), never baked into the image.
#   pipeline  DVC + Prefect + MLflow for training, evaluation and orchestration. The project
#             is bind-mounted, because DVC needs the git repository and its cache.
#
#   docker build -t support-copilot:latest .
#   docker build --target pipeline -t support-copilot-pipeline:latest .

# ---------------------------------------------------------------------------- base
FROM python:3.9-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/copilot/.cache/huggingface

RUN useradd --create-home --uid 1000 copilot
WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Bake the sentence-embedding model (used by the kNN member and the RAG retriever)
# so containers start without network access.
USER copilot
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
USER root

# ---------------------------------------------------------------------------- pipeline
FROM base AS pipeline

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory '*'
COPY requirements-pipeline.txt .
RUN pip install -r requirements-pipeline.txt

ENV PREFECT_HOME=/home/copilot/.prefect \
    PREFECT_UI_STATIC_DIRECTORY=/home/copilot/prefect-ui
USER copilot
# Created as the app user so a fresh prefect-data volume inherits the right owner; the UI
# build lives outside the volume (Prefect writes it at start, site-packages is read-only).
RUN mkdir -p /home/copilot/.prefect /home/copilot/prefect-ui
# The working directory and PYTHONPATH are set by docker-compose to the mounted project.
CMD ["python", "-m", "copilot.orchestration.flows", "training"]

# ---------------------------------------------------------------------------- serve
FROM base AS serve

ENV PYTHONPATH=/srv/src:/srv

COPY --chown=copilot:copilot pyproject.toml params.yaml ./
COPY --chown=copilot:copilot configs ./configs
COPY --chown=copilot:copilot src ./src
COPY --chown=copilot:copilot app ./app
COPY --chown=copilot:copilot .streamlit ./.streamlit
COPY --chown=copilot:copilot data/faq ./data/faq
COPY --chown=copilot:copilot docker/entrypoint.sh /usr/local/bin/entrypoint
RUN chmod +x /usr/local/bin/entrypoint && mkdir -p /srv/data/db /srv/models /srv/reports /srv/logs && chown -R copilot:copilot /srv

USER copilot
EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:' + ('8000/health' if 'uvicorn' in open('/proc/1/cmdline').read() else '8501/_stcore/health'), timeout=4).status == 200 else 1)"
ENTRYPOINT ["entrypoint"]
CMD ["app"]
