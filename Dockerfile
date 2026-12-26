# ---------- Stage 1: Build React + Vite frontend ----------
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontpage

COPY frontpage/package.json frontpage/package-lock.json ./
RUN npm ci

COPY frontpage/ ./
RUN npm run build

# ---------- Stage 2: Python backend runtime ----------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HISTORY_FILE=/app/data/chat_history.json \
    USERS_FILE=/app/data/users.json \
    LEARNED_QA_FILE=/app/data/learned_medical_qa.jsonl \
    PORT=8080

WORKDIR /app

# Minimal OS packages (curl for Docker healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the image smaller and avoid CUDA downloads
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch

# Copy packaging files & source so `-e .` in requirements.txt succeeds
COPY requirements.txt setup.py ./
COPY src/ ./src/
RUN pip install -r requirements.txt

# Copy backend app, reference data, and built frontend
COPY app.py ./
COPY Data/ ./Data/
COPY --from=frontend-builder /app/frontpage/dist ./frontpage/dist

# Ensure writable data & Hugging Face cache directories
RUN mkdir -p /app/data /app/.cache/huggingface

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["python", "app.py"]
