FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

FROM base AS dependencies

COPY services/shared/requirements.txt /tmp/shared-requirements.txt
COPY services/search_api/requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/shared-requirements.txt && \
    pip install --no-cache-dir -r /tmp/requirements.txt

FROM dependencies AS runtime

WORKDIR /app

COPY services/shared /app/services/shared
COPY services/search_api /app/services/search_api

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

VOLUME /data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "services.search_api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

