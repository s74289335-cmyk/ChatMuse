FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# System deps (PyMuPDF wheels usually don't need build tools, but keep minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Default hashed embeddings are fully offline. To use sentence-transformers in the image,
# build with: docker build --build-arg EMBEDDING_BACKEND=sentence-transformers .
ARG EMBEDDING_BACKEND=hashed
RUN if [ "$EMBEDDING_BACKEND" = "sentence-transformers" ]; then \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"; \
    fi

COPY app ./app
COPY .env.example ./.env.example
COPY README.md ./README.md

RUN mkdir -p /app/data/uploads /app/data/chroma

EXPOSE 8080

# Cloudflare Containers / generic container platforms provide PORT.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
