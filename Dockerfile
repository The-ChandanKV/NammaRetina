# ── Frontend (Vite landing page) ─────────────────────────────────────────────
FROM node:22-bookworm-slim AS landing
WORKDIR /app/landing-source
COPY landing-source/package.json landing-source/package-lock.json* ./
RUN npm ci
COPY landing-source/ ./
RUN npm run build

# Convert the exact public trained artifact on the build machine. The web
# process only needs the small LiteRT interpreter, not the TensorFlow runtime.
FROM python:3.11-slim-bookworm AS model-export
ENV PYTHONUNBUFFERED=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN pip install --no-cache-dir tensorflow-cpu==2.20.0 numpy==2.2.6 opencv-python-headless==4.12.0.88 python-dotenv gdown ai-edge-litert==2.1.0
COPY config.py model_loader.py lite_model.py export_lite.py ./
ARG MODEL_URL
ARG MODEL_SHA256
RUN mkdir -p /artifacts && if [ -n "$MODEL_URL" ] && [ -n "$MODEL_SHA256" ]; then python export_lite.py /artifacts/retina.tflite; else echo 'Model URL and checksum are required to export a production classifier'; fi

# ── Backend (Flask + ML) ─────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_LITE_PATH=/app/model-artifacts/retina.tflite \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8080

WORKDIR /app

# OpenCV / matplotlib system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN sed '/^tensorflow$/d; /^keras$/d' requirements.txt > /tmp/runtime-requirements.txt && pip install --upgrade pip && pip install -r /tmp/runtime-requirements.txt ai-edge-litert==2.1.0

COPY . .
COPY --from=model-export /artifacts/ /app/model-artifacts/

# Overlay freshly built public landing assets (do not ship PHI here)
COPY --from=landing /app/static/landing /app/static/landing

RUN mkdir -p models static/uploads static/heatmaps static/reports static/simulations

EXPOSE 8080

# Longer timeout: first boot may download MODEL_URL + load TensorFlow
CMD gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 180 --graceful-timeout 30 wsgi:app
