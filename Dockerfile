# Support Copilot: one image, two processes (Streamlit app or REST API).
# Models and data are DVC artifacts: mount them (see docker-compose.yml) or run
# `dvc pull` before building; they are not baked into the image.
FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/copilot/.cache/huggingface \
    PYTHONPATH=/srv/src:/srv

RUN useradd --create-home --uid 1000 copilot
WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Bake the sentence-embedding model (used by the kNN member and the RAG retriever)
# so containers start without network access.
USER copilot
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
USER root

COPY --chown=copilot:copilot pyproject.toml params.yaml ./
COPY --chown=copilot:copilot configs ./configs
COPY --chown=copilot:copilot src ./src
COPY --chown=copilot:copilot app ./app
COPY --chown=copilot:copilot .streamlit ./.streamlit
COPY --chown=copilot:copilot data/faq ./data/faq
COPY --chown=copilot:copilot docker/entrypoint.sh /usr/local/bin/entrypoint
RUN chmod +x /usr/local/bin/entrypoint && mkdir -p /srv/data/db /srv/models /srv/reports && chown -R copilot:copilot /srv

USER copilot
EXPOSE 8501 8000
ENTRYPOINT ["entrypoint"]
CMD ["app"]
