# ── Frontend (Vite landing page) ─────────────────────────────────────────────
FROM node:22-bookworm-slim AS landing
WORKDIR /app/landing-source
COPY landing-source/package.json landing-source/package-lock.json* ./
RUN npm ci
COPY landing-source/ ./
RUN npm run build

FROM scratch AS weights

# Convert the exact public trained artifact on the build machine. The web
# process only needs the small LiteRT interpreter, not the TensorFlow runtime.
FROM python:3.11-slim-bookworm AS model-export
ENV PYTHONUNBUFFERED=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt ai-edge-litert==2.1.0
COPY config.py model_loader.py lite_model.py export_lite.py ./
ARG MODEL_URL
ARG MODEL_SHA256
RUN --mount=from=weights,target=/weights \
    mkdir -p /artifacts && python export_lite.py /artifacts/retina.tflite

# ── Backend (Flask + ML) ─────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_LITE_PATH=/app/model-artifacts/retina.tflite \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    MALLOC_MMAP_THRESHOLD_=131072 \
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

COPY requirements-runtime.txt .
RUN pip install -r requirements-runtime.txt ai-edge-litert==2.1.0 && pip check

COPY . .
COPY --from=model-export /artifacts/ /app/model-artifacts/

# Overlay freshly built public landing assets (do not ship PHI here)
COPY --from=landing /app/static/landing /app/static/landing

RUN mkdir -p models static/uploads static/heatmaps static/reports static/simulations
RUN if [ -s "$MODEL_LITE_PATH" ]; then python -m tests.inference_smoke; else echo 'WARNING: redirect-only image, clinical startup disabled'; fi

EXPOSE 8080

# Longer timeout: first boot may download MODEL_URL + load TensorFlow
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 180 --graceful-timeout 30 wsgi:app"]
