FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

FROM base AS dependencies

COPY services/shared/requirements.txt /tmp/shared-requirements.txt
COPY services/telegram_bot/requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/shared-requirements.txt && \
    pip install --no-cache-dir -r /tmp/requirements.txt

FROM dependencies AS runtime

WORKDIR /app

COPY services/shared /app/services/shared
COPY services/telegram_bot /app/services/telegram_bot

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "-m", "services.telegram_bot.bot"]

