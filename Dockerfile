# Dockerfile — Image Denoising Comparator (DnCNN vs Gaussian Filter)
# Kelompok 1 HIHU — Proyek UAS Deep Learning
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# Dependensi sistem minimal untuk OpenCV headless & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Instal PyTorch CPU-only terlebih dahulu agar ukuran image jauh lebih ringan & cepat di-push
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Instal sisa dependensi aplikasi Streamlit + PyTorch
COPY requirements-streamlit.txt .
RUN grep -viE '^torch([<>=!~].*)?$' requirements-streamlit.txt > /tmp/req_notorch.txt \
    && pip install --no-cache-dir -r /tmp/req_notorch.txt \
    && rm -f /tmp/req_notorch.txt

# Salin source code, bobot model, sampel demo & hasil evaluasi BSD68
COPY .streamlit/ ./.streamlit/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY weights/ ./weights/
COPY samples/ ./samples/
COPY results/ ./results/
COPY app.py README.md ./

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
