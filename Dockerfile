FROM python:3.12-slim

# Prevent .pyc files, stream logs immediately, and cap OpenMP threads for container vCPUs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    PORT=8000

WORKDIR /app

# Install Tesseract OCR (English + Hindi) and OpenCV shared runtime libraries (including libGL.so.1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for optimal Docker layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source
COPY backend ./backend
COPY frontend ./frontend

# Run as an unprivileged user and verify all native C++/OpenCV/FastAPI imports at build time
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser
RUN python -c "import cv2, backend.main; print('Build-time import check OK — OpenCV:', cv2.__version__)"

EXPOSE 8000

# Bind to 0.0.0.0, run as PID 1 via exec for clean SIGTERM shutdowns, and honor Railway's $PORT
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
