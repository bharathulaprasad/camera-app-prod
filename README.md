# Raspberry Pi AI Security Camera (YOLOv8 + Flask + Docker)

A lightweight, containerized AI motion and object detection camera system built for Raspberry Pi. It streams live video over the web, identifies people, animals, and vehicles using **YOLOv8n ONNX**, speaks alerts directly in the user's browser, monitors Pi hardware health, and tunnels securely to the internet via **ngrok**.

![AI Camera Detection Demo](assets/demo.gif)

## Features
- **Motion-Triggered YOLOv8n Detection:** Uses OpenCV background subtraction to trigger YOLOv8n ONNX inference only when movement occurs, keeping Raspberry Pi CPU usage low and live FPS smooth.
- **Target Object Filtering:** Recognizes people, animals (dog, cat, bird, horse, etc.), and vehicles while ignoring static background objects and false alarms.
- **Browser Voice Alerts:** Speaks detected object alerts directly through the viewer's web browser (`Web Speech API`)—no speaker required on the Raspberry Pi.
- **Live Pi Telemetry:** Real-time dashboard showing CPU temperature, free SD card space, RAM usage, and live stream FPS.
- **Automatic Storage Retention:** Automatically keeps only the latest 20 snapshots and 20 video clips so the SD card never fills up.
- **Dockerized + Remote Access:** Ready-to-run `docker-compose.yml` bundling the Flask camera app and an `ngrok` HTTPS tunnel with Basic Auth protection.

## Project Structure
```text
├── app.py                 # Flask server, motion detector, background YOLOv8 worker & telemetry API
├── templates/
│   └── index.html         # Live dashboard UI, browser voice alerts & video player
├── assets/
│   └── demo.gif           # Demo preview of AI detection & telemetry overlay
├── yolov8n.onnx           # Pre-exported YOLOv8 nano ONNX model
├── Dockerfile             # Python 3.11 slim container with OpenCV headless
├── docker-compose.yml     # Runs camera-app + ngrok tunnel services
├── requirements.txt       # Python dependencies
└── .env.example           # Environment variable template
```

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/bharathulaprasad/camera-app-prod
   cd camera-app-prod
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   nano .env
   ```
   Set your `NGROK_AUTHTOKEN`, `FLASK_USER`, and a strong `FLASK_PASSWORD`.

3. **Start with Docker Compose:**
   ```bash
   docker compose up -d --build
   ```

4. **Get your public ngrok URL:**
   ```bash
   curl -s http://localhost:4040/api/tunnels | grep -o '"public_url":"https://[^"]*' | cut -d'"' -f4
   ```

## License
MIT
