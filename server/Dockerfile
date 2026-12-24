FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF"
ENV PIP_PREFER_BINARY=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt
COPY app.py .
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
