# Python 3.11 is the version named in the project brief.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY apps/bot/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements.txt

COPY apps/__init__.py /app/apps/__init__.py
COPY apps/bot /app/apps/bot

CMD ["python", "-m", "apps.bot.main"]
