# Embedding Service Dockerfile
# 
# NOTE: This is a development/testing service using local sentence-transformers models.
# For production, this will be replaced with Triton Inference Server.
# 
# The API interface (POST /embed) is designed to be compatible with Triton:
# - Input: {"texts": List[str], "model": Optional[str]}
# - Output: {"embeddings": List[List[float]], "model": str, "dimension": int, ...}
# - All embeddings are L2-normalized for cosine similarity
#
# Migration path to Triton:
# 1. Replace this service with Triton Inference Server
# 2. Update search-api to use Triton HTTP/gRPC client
# 3. API format remains the same (drop-in replacement)

# Use NVIDIA CUDA base image for GPU support
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04 AS base

WORKDIR /app

RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3-pip \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.11 /usr/bin/python

FROM base AS dependencies

COPY services/shared/requirements.txt /tmp/shared-requirements.txt
COPY services/embedding/requirements.txt /tmp/requirements.txt

RUN pip install --default-timeout=100 --no-cache-dir --upgrade pip && \
    pip install --default-timeout=100 --no-cache-dir -r /tmp/shared-requirements.txt && \
    pip install --default-timeout=100 --no-cache-dir -r /tmp/requirements.txt

FROM dependencies AS runtime

WORKDIR /app

COPY services/shared /app/services/shared
COPY services/embedding /app/services/embedding

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8001/health || exit 1

# Single worker for local model inference
# Note: For Triton, concurrency is handled by the inference server itself
# This service uses single worker to avoid model loading overhead
CMD ["uvicorn", "services.embedding.app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
