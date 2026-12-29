FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shared ./shared
COPY services ./services

ENV PYTHONPATH=/app
ENV ARTIFACTS_DIR=/artifacts

RUN mkdir -p /artifacts

CMD ["python", "-c", "print('set service command')"]
