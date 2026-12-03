# syntax=docker/dockerfile:1
# Public demo image (MC_MODE=demo): Linux, CPU only. No MLX (speech-to-text runs on the Mac),
# no Node (the web UI is static files inside the package), no secrets (they come from
# deploy/app.env at run time). Built on the server: see docs/deploy.md.

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# ------------------------------------------------------------ build: venv and model
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src

# Dependencies first, exactly as locked: this layer is reused while only the code changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# The project itself, installed as a regular package (web UI and migrations included).
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# The embedding model at its pinned revision, baked in: the container never downloads.
ENV HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1
RUN /app/.venv/bin/python -c \
    "from meeting_copilot.kb.embeddings import E5OnnxEmbedder; E5OnnxEmbedder().load()"

# ------------------------------------------------------------ runtime
FROM ${PYTHON_IMAGE}

# An unprivileged user; /data is the only writable place (docker-compose mounts a volume).
RUN useradd --system --uid 10001 --user-group --home-dir /nonexistent --no-create-home mc \
    && mkdir /data && chown mc:mc /data

COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/hf /opt/hf
# The fictional demo corpus and its example questions, for `mc seed-demo`.
COPY bench/kb /app/bench/kb

WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MC_MODE=demo \
    MC_DATA_DIR=/data \
    MC_API_HOST=0.0.0.0 \
    MC_API_PORT=8000 \
    MC_EMBEDDING_MODEL=e5-small

USER mc
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["mc", "serve"]
