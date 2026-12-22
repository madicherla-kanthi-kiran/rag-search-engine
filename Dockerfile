# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
WORKDIR /build
COPY pyproject.toml README.md ./
COPY ragsearch ./ragsearch
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 HOST=0.0.0.0
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /install /usr/local
COPY examples/corpus ./examples/corpus
COPY scripts/serve.py scripts/health_check.py ./scripts/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD-SHELL python scripts/health_check.py --url "http://127.0.0.1:${PORT:-8000}/health"
# scripts/serve.py honours $PORT (injected by Render) and preloads the
# example corpus; the index itself is in-memory and resets on restart.
CMD ["python", "scripts/serve.py"]
