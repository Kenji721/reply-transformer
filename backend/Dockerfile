FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY src/ src/
COPY backend/ backend/
COPY configs/runpod_176m_4b.json configs/runpod_176m_4b.json
COPY configs/tokenizers/byte_bpe_8k_v2.json configs/tokenizers/byte_bpe_8k_v2.json
RUN mkdir -p /app/checkpoints
ENV PYTHONPATH=/app:/app/src PORT=7860 UVICORN_ACCESS_LOG=false
CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
