# Free 24/7 Cloud Hosting Dockerfile (Hugging Face Spaces - 16 GB RAM Free Tier, or Railway/Render)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    flac \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt httpx

COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser web ./web
COPY --chown=appuser:appuser yolo11n.pt ./yolo11n.pt

RUN mkdir -p /app/runs /app/data/tts_cache_km /app/data/osm_cache && chown -R appuser:appuser /app/runs /app/data

USER appuser
ENV HOME=/home/appuser \
    PYTHONUNBUFFERED=1 \
    PORT=7860

EXPOSE 7860
CMD ["sh", "-c", "python scripts/run_web_app.py --host 0.0.0.0 --port ${PORT:-7860} --weights yolo11n.pt"]
