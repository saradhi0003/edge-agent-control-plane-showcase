FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY edge_runtime ./edge_runtime
COPY pyproject.toml README.md ./

ENV EDGE_RUNTIME_DATA_DIR=/app/data
ENV OLLAMA_BASE_URL=http://ollama:11434
VOLUME ["/app/data"]

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "edge_runtime.api:app", "--host", "0.0.0.0", "--port", "8000"]
