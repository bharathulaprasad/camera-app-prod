#!/bin/bash
cd /home/raspberrypi/camera_app_prod

# Export all variables from .env
set -a
source .env
set +a
# Print ngrok version (or warn if missing)
if command -v ngrok >/dev/null 2>&1; then
    echo "ngrok version: $(ngrok version)"
else
    echo "Error: ngrok is not installed!"
    exit 1
fi
# Stop any existing instances
pkill -f app.py 2>/dev/null
pkill -f ngrok 2>/dev/null

# Start Flask and ngrok in background
nohup python3 app.py > flask.log 2>&1 &
nohup ngrok http ${FLASK_PORT:-5000} > ngrok.log 2>&1 &

sleep 3
echo "Public URL:"
curl -s http://localhost:4040/api/tunnels | grep -o '"public_url":"https://[^"]*' | cut -d'"' -f4
