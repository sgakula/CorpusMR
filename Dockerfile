FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only PyTorch first (the default Linux wheel bundles several GB of CUDA libraries we never use)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY vcmr/ vcmr/
COPY scripts/ scripts/

# ---------- Serving ----------
FROM base AS serve

EXPOSE 8000
CMD ["python", "scripts/serve.py"]

# ---------- Ingestion (same image, no GPU needed — all heavy work is via Gemini API) ----------
FROM base AS ingest

CMD ["python", "scripts/ingest.py", "/data/videos"]
