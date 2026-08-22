FROM python:3.11-slim

WORKDIR /app

# System deps for psycopg2 (PostgreSQL client library)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

# Train and register a model at build time so the image is
# self-contained and serves predictions immediately on start.
RUN python -m app.model_training

EXPOSE 5000

ENV API_HOST=0.0.0.0
ENV API_PORT=5000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5000"]
