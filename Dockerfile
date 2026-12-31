# syntax=docker/dockerfile:1

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    DATABASE_PATH=/app/data/documents.db \
    FAISS_INDEX_PATH=/app/data/faiss_index.bin \
    OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 \
    OLLAMA_MODEL=qwen2.5-coder:7b

WORKDIR /app

# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels
RUN pip install "torch>=2.2.0" --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Create non-root user and persistent data/cache directories
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/.cache/huggingface \
    && chown -R appuser:appuser /app

# Copy application source and Streamlit configuration
COPY --chown=appuser:appuser app.py chunking.py database.py ingestion.py llm.py vector_store.py sample_regulations.txt ./
COPY --chown=appuser:appuser .streamlit ./.streamlit

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
