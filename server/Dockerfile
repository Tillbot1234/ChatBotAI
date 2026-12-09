FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/data/huggingface
RUN mkdir -p /data/huggingface
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
