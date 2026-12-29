ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

COPY --from=ghcr.io/astral-sh/uv:0.7.12 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --locked --no-dev --no-editable \
    && groupadd --system tinyrec \
    && useradd --system --gid tinyrec --home-dir /data --create-home tinyrec \
    && chown -R tinyrec:tinyrec /data

ENV PATH="/app/.venv/bin:$PATH"
USER tinyrec
VOLUME ["/data"]
EXPOSE 8000

ENTRYPOINT ["tiny-rec"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--db", "/data/service.sqlite"]
