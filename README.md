# AI-Powered Fall Detection & WhatsApp Alert

Real-time person fall detection with YOLO + OpenCV and instant WhatsApp snapshot alerts via Twilio.

## Features
- Real-time detection + tracking
- Snapshot image with bounding box
- WhatsApp alert with ID & timestamp
- Works with webcam, IP/CCTV stream, or files

## Setup
```bash
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
cp .env.example .env  # fill values

