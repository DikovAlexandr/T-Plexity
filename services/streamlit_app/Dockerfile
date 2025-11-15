FROM python:3.11-slim as base

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

FROM base as dependencies

COPY services/shared/requirements.txt /tmp/shared-requirements.txt
COPY services/streamlit_app/requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/shared-requirements.txt && \
    pip install --no-cache-dir -r /tmp/requirements.txt

FROM dependencies as runtime

WORKDIR /app

COPY services/shared /app/services/shared
COPY services/streamlit_app /app/services/streamlit_app

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "services/streamlit_app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

