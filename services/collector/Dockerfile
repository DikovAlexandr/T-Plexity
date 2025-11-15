FROM python:3.11-slim as base

WORKDIR /app

FROM base as dependencies

COPY services/shared/requirements.txt /tmp/shared-requirements.txt
COPY services/collector/requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/shared-requirements.txt && \
    pip install --no-cache-dir -r /tmp/requirements.txt

FROM dependencies as runtime

WORKDIR /app

COPY services/shared /app/services/shared
COPY services/collector /app/services/collector

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

VOLUME /app/sessions
VOLUME /app/config

CMD ["python", "-u", "-m", "services.collector.main"]
