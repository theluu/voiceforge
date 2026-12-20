FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY voiceforge ./voiceforge
RUN pip install --no-cache-dir '.[speech]'
COPY docs ./docs
RUN mkdir -p /app/data/raw /app/data/processed /app/data/exports
EXPOSE 8000
CMD ["uvicorn", "voiceforge.api:app", "--host", "0.0.0.0", "--port", "8000"]

