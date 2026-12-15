# syntax=docker/dockerfile:1
# Public demo image (MC_MODE=demo): Linux, CPU only. No MLX (speech-to-text runs on the Mac),
# no Node (the web UI is static files inside the package), no secrets (they come from
# deploy/app.env at run time). Built on the server: see docs/deploy.md.
#
# Layers go from the slowest-changing to the fastest: the locked dependencies, the embedding
# model, then the code. A change in src/ or README.md reruns only the project install and
# adds one layer of a few megabytes, not a fresh copy of the dependencies and the model.

# The base image is a floating tag on purpose: each update builds with `--pull` and gets the
# latest Debian and Python security fixes (docs/deploy.md). Build tools are pinned by digest.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# ------------------------------------------------------------ deps: venv and model
FROM ${PYTHON_IMAGE} AS deps
COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src

# Dependencies exactly as locked; the project itself is installed in the next stage.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# The embedding model at its pinned revision, baked in: the container never downloads.
# Repo, revision and file names repeat those in kb/embeddings.py: a test keeps them equal,
# and the build stage below loads the model with downloads switched off.
ARG E5_REPO=intfloat/multilingual-e5-small
ARG E5_REVISION=614241f622f53c4eeff9890bdc4f31cfecc418b3
ENV HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1
RUN /app/.venv/bin/python <<EOF
import os
from huggingface_hub import hf_hub_download
for name in ("onnx/model.onnx", "onnx/tokenizer.json"):
    hf_hub_download(os.environ["E5_REPO"], name, revision=os.environ["E5_REVISION"])
EOF

# ------------------------------------------------------------ build: the project
FROM deps AS build
# Installed as a regular package (web UI and migrations included). README.md and LICENSE
# belong here: the package metadata needs them, the dependencies do not.
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
# The code finds the model it expects, with downloads switched off.
RUN HF_HUB_OFFLINE=1 /app/.venv/bin/python -c \
    "from meeting_copilot.kb.embeddings import E5OnnxEmbedder; E5OnnxEmbedder().load()"
# Only the project's own files move on to the runtime image; the rest comes from deps.
# (Relative paths from /: cp --parents in Debian's coreutils fails on absolute ones.)
RUN mkdir /project && cd / && cp -a --parents \
    app/.venv/lib/python3.*/site-packages/meeting_copilot \
    app/.venv/lib/python3.*/site-packages/meeting_copilot-*.dist-info \
    app/.venv/bin/mc \
    /project

# ------------------------------------------------------------ runtime
FROM ${PYTHON_IMAGE}

# An unprivileged user; /data is the only writable place (docker-compose mounts a volume).
RUN useradd --system --uid 10001 --user-group --home-dir /nonexistent --no-create-home mc \
    && mkdir /data && chown mc:mc /data

# Unchanged between code updates, so these layers are reused as they are.
COPY --from=deps /app/.venv /app/.venv
COPY --from=deps /opt/hf /opt/hf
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

# The code: the only layer that changes on an update. Then a check that nothing is missing.
COPY --from=build /project/ /
RUN python -c "import meeting_copilot.api" && mc --help > /dev/null

USER mc
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["mc", "serve"]
