# Use Debian slim (glibc) rather than Alpine (musl): vowpalwabbit and scikit-learn
# publish prebuilt manylinux wheels for linux/amd64 and linux/arm64, avoiding C++/Boost builds.
ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-editable --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:${PYTHON_VERSION}-slim AS runtime-base

LABEL org.opencontainers.image.description="Local multi-interest recommendations with Vowpal Wabbit and learned event scoring" \
      org.opencontainers.image.url="https://github.com/john-ades/tiny-rec" \
      org.opencontainers.image.source="https://github.com/john-ades/tiny-rec" \
      org.opencontainers.image.documentation="https://github.com/john-ades/tiny-rec/tree/main/docs" \
      org.opencontainers.image.licenses="0BSD"

# Limit BLAS thread pools to 1 thread per operation so concurrent FastAPI worker
# threads do not oversubscribe CPU cores.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
RUN groupadd --system tinyrec \
    && useradd --system --gid tinyrec --home-dir /data --create-home tinyrec \
    && chown -R tinyrec:tinyrec /data
COPY --from=builder /app/.venv /app/.venv

# Optional 10-app interactive showcase:
#   docker build --target simulations -t tiny-rec-simulations .
FROM runtime-base AS simulations
LABEL org.opencontainers.image.title="tiny-rec-simulations"
COPY simulations ./simulations
USER tinyrec
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/catalogs', timeout=3).read()"]
ENTRYPOINT ["python", "-m", "simulations"]
CMD ["--host", "0.0.0.0", "--port", "8765", "--data", "/data/simulations"]

# Default production service image (published to ghcr.io/john-ades/tiny-rec):
#   docker build -t tiny-rec .
FROM runtime-base AS service
LABEL org.opencontainers.image.title="tiny-rec"
USER tinyrec
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).read()"]
ENTRYPOINT ["tiny-rec"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--db", "/data/service.sqlite"]
