FROM python:3.12-slim

WORKDIR /app

# System deps for healthcheck and entrypoint
RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Make entrypoint executable
RUN chmod +x entrypoint.sh

# Verify critical files exist
RUN test -f checkpoints/sac_final.pt && echo "SAC checkpoint OK" || echo "WARNING: no SAC checkpoint"
RUN test -f data/embeddings_cache.json && echo "Embeddings cache OK" || echo "WARNING: no embeddings cache"
RUN test -f openenv.yaml && echo "openenv.yaml OK"

# Environment variables expected by hackathon grader / OpenEnv
ENV API_BASE_URL=""
ENV MODEL_NAME="gpt-4o-mini"
ENV HF_TOKEN=""
ENV API_KEY=""
ENV OPENAI_API_KEY=""
ENV mock_api_base_url="http://localhost:8000"
ENV SAC_CHECKPOINT_PATH="checkpoints/sac_final.pt"

# HF Spaces expects port 7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -sf http://localhost:7860/health || exit 1

# Start mock backend + OpenEnv server
CMD ["bash", "entrypoint.sh"]
