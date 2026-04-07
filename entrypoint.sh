#!/bin/bash
set -e

# Start the mock business backend in the background
echo "[entrypoint] Starting mock backend on port 8000..."
uvicorn mock.server:app --host 0.0.0.0 --port 8000 &
MOCK_PID=$!

# Wait for mock to be ready
for i in $(seq 1 30); do
    if curl -sf http://localhost:8000/rl-cas/health > /dev/null 2>&1; then
        echo "[entrypoint] Mock backend ready."
        break
    fi
    sleep 1
done

# Start the OpenEnv server in the foreground
echo "[entrypoint] Starting OpenEnv server on port 7860..."
exec uvicorn src.service.environment.openenv_server:app --host 0.0.0.0 --port 7860
