FROM python:3.11-slim

WORKDIR /app

# System libraries needed by OpenCV video/image codecs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libv4l-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py yolov8n.onnx ./
COPY templates/ ./templates/

RUN mkdir -p images videos

EXPOSE 5000
CMD ["python3", "-u", "app.py"]
