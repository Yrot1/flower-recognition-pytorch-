FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install CPU-only PyTorch & torchvision first to keep image compact and avoid CUDA overhead
COPY requirements.docker.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchvision==0.26.0 \
    && pip install --no-cache-dir -r requirements.docker.txt

# Copy application source, frontend assets, sample images and trained model artifacts
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY models/best_model.pth ./models/best_model.pth
COPY models/model_config.json ./models/model_config.json
COPY models/eval_results.json ./models/eval_results.json
COPY dataset/samples/ ./dataset/samples/

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"

CMD ["gunicorn", "-b", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "src.app:app"]
