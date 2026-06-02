FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PORT=8000 \
    LLM_BACKEND=offline \
    EMBEDDINGS_BACKEND=tfidf

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data
COPY web ./web

EXPOSE 8000

# Lightweight container healthcheck against the /health endpoint.
HEALTHCHECK --interval=30s --timeout=4s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys; p=os.getenv('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://localhost:{p}/health').status==200 else 1)"

# Shell form so $PORT (set by Render/Cloud Run/etc.) is honored; defaults to 8000 locally.
CMD gunicorn -b 0.0.0.0:${PORT:-8000} -w 2 --timeout 120 support_assistant.wsgi:app
