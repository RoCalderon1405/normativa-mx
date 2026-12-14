FROM python:3.12-slim
WORKDIR /srv
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/srv/.hf
COPY pyproject.toml ./
COPY app ./app
COPY evals ./evals
RUN pip install .
# Download the embedding and reranking models at build time so the first request is fast.
RUN python -c "from app.embed import load_models; load_models()"
COPY scripts ./scripts
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
