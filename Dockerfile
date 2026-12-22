FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

# Production image installs non-editable `.[gcp]` (including asyncpg/psycopg for Cloud SQL
# and google-cloud-modelarmor) and expects `CARD_MARKETPLACE_PROVIDER=http_json`
# (local mock fixtures live in the repo checkout).
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[gcp]" \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn cardwatch.server:api --host 0.0.0.0 --port ${PORT:-8080}"]
