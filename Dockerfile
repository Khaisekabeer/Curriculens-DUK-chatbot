# syntax=docker/dockerfile:1.7
# ======================================================================
# DUK AI Tutor — production image
#
#   Stage 1 "builder": install Python deps into a virtualenv and download
#                      the embedding + reranker models (needs internet).
#   Stage 2 "runtime": copy only the venv, the models and our code into a
#                      clean slim image. No compilers, no pip cache.
#
# Build:  docker build -t duk-tutor .
# ======================================================================

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------------
# Stage 1: builder
# ---------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

ARG TORCH_VERSION=2.11.0
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG CROSS_ENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf

RUN python -m venv /opt/venv

# CPU-only PyTorch: ~200 MB instead of ~2.5 GB for the CUDA build. Our app
# only runs two small encoders; the big LLM runs inside Ollama.
# --mount=type=cache keeps pip's download cache between builds (BuildKit).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}"

# Copy requirements BEFORE the code: this layer is only rebuilt when
# requirements.txt changes, not every time you edit a .py file.
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Bake the models into the image so the container works offline and starts fast.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${CROSS_ENCODER_MODEL}')"


# ---------------------------------------------------------------------
# Stage 2: runtime
# ---------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    DUK_OLLAMA_HOST=http://ollama:11434

# Never run as root inside a container
RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /opt/hf /opt/hf
COPY --chown=app:app duk_tutor ./duk_tutor
COPY --chown=app:app evals ./evals
COPY --chown=app:app crawl.py ingest.py chatbot.py evaluate.py ./
RUN mkdir -p /app/data /app/models && chown -R app:app /app

USER app
EXPOSE 8000

# Docker marks the container "unhealthy" if /api/health stops answering
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "duk_tutor.api:app", "--host", "0.0.0.0", "--port", "8000"]
