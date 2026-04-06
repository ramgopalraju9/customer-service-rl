FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (layer-cached)
COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

# Copy project source
COPY . .

EXPOSE 8080

# Start the OpenEnv server via uvicorn
CMD ["uvicorn", "src.service.environment.openenv_server:app", "--host", "0.0.0.0", "--port", "8080"]
