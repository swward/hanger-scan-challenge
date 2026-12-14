FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libgles2 libgomp1 libglib2.0-0 libusb-1.0-0 libx11-6 libxext6 libidn2-0 libudev1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build the hangar reference cloud now, so the first visitor does not wait for it.
RUN python tools/warm_cache.py
# Hosts like Hugging Face Spaces run as a non-root user; the app writes job files and caches at runtime.
RUN mkdir -p /srv/runs /srv/.cache && chmod -R a+rwX /srv
ENV PORT=8000 DEV_MODE=0 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT','8000'))"]
# One process, one worker thread: job state lives in memory, so do not scale this horizontally.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
