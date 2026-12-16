#!/bin/bash
pkill -f app.py 2>/dev/null
pkill -f ngrok 2>/dev/null
echo "Stopped Flask and ngrok."
