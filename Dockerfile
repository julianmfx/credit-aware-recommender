# Image for the recommender API. No Python, uv or make needed on the host.
# Build and run with `docker compose up --build` (see compose.yaml).

FROM python:3.14-slim

# libgomp1: the OpenMP runtime that implicit and faiss need at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pinned: a new uv release must not change the build. pyproject.toml requires
# uv_build >=0.13.5,<0.14.0, so move both together.
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1

# Layer 1: dependencies only (cached until pyproject.toml or uv.lock change).
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Layer 2: the project itself. Editable install, so recsys.config finds /app/data.
COPY src ./src
RUN uv sync --locked --no-dev

# The image has no .git, so `serve train` cannot read the commit. Pass it at
# build time (compose does this); empty means train refuses, as with a dirty tree.
ARG IMAGE_COMMIT=""
ENV RECSYS_IMAGE_COMMIT=$IMAGE_COMMIT

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8765
ENTRYPOINT ["/entrypoint.sh"]
