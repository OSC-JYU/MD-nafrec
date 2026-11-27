# CPU image. nafrec requires Python 3.11+ (its README uses 3.12).
FROM python:3.12-slim

WORKDIR /app

# Models download from Hugging Face on first use into MODELS_DIR; mount a volume on /models to keep them.
ENV PYTHONUNBUFFERED=1 \
    DEVICE=cpu \
    MODELS_DIR=/models \
    HF_HOME=/models/hf

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py service.json ./
COPY help/index.md ./help/index.md
RUN mkdir -p /app/output /app/uploads /models

EXPOSE 9016

CMD ["python", "api.py"]
