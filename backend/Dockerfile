FROM python:3.12-slim
WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY src/ src/
COPY backend/ backend/
COPY configs/runpod_176m_4b.json configs/runpod_176m_4b.json
COPY configs/tokenizers/byte_bpe_8k_v2.json configs/tokenizers/byte_bpe_8k_v2.json

# Mount checkpoints at runtime into /app/checkpoints and point env vars such as:
#   REPLY_FINAL_MODEL_PATH=/app/checkpoints/final/model.pt
#   REPLY_DPO_MODEL_PATH=/app/checkpoints/dpo_nll/model.pt
#   REPLY_MIDTRAIN_MODEL_PATH=/app/checkpoints/midtrain_conv/model.pt
#   REPLY_API_TOKEN=<shared-secret-with-vercel-proxy>
# Set REPLY_WEIGHT_DTYPE=bf16 on CPU containers with tight RAM (~352 MB vs ~696 MB FP32).
RUN mkdir -p /app/checkpoints

ENV PYTHONPATH=/app:/app/src \
    PORT=7860 \
    UVICORN_ACCESS_LOG=false \
    REPLY_WEIGHT_DTYPE=fp32 \
    REPLY_RATE_LIMIT_PER_MIN=30

EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
