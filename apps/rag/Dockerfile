# Python 3.11 is the version named in the project brief.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY apps/rag/requirements.txt /tmp/requirements.txt

# Prefer CPU-only PyTorch to keep the image manageable. Fall back to the
# default wheel when the CPU index is not reachable from the build network.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip \
    && (pip install torch --index-url "${TORCH_INDEX_URL}" || pip install torch) \
    && pip install -r /tmp/requirements.txt

COPY apps /app/apps
COPY scripts /app/scripts

EXPOSE 8001

HEALTHCHECK --interval=10s --timeout=5s --retries=30 --start-period=20s \
    CMD curl -fsS http://localhost:8001/api/v1/health || exit 1

CMD ["uvicorn", "apps.rag.api:app", "--host", "0.0.0.0", "--port", "8001"]
