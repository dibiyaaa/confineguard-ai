# CONFINEGUARD AI

Confined Space Entry/Exit & Real-Time Occupancy Control System built with **FastAPI**, **Ultralytics YOLOv8**, **ByteTrack**, and **HTML5 Canvas / WebRTC `getUserMedia`**.

## Features

- **Live Webcam Monitoring (`getUserMedia`)**
  - Prominent **Start Webcam**, **Stop Webcam**, and **Restart Camera** controls
  - Real-time camera frame streaming over WebSocket (`/ws/webcam`) to the Python FastAPI YOLOv8 backend
  - Live bounding boxes, ByteTrack tracking IDs, zone labels, and centroid indicators rendered on the video overlay
  - Full camera hardware resource release (`MediaStreamTrack.stop()`) when stopping or switching modes
  - Actionable error handling for **camera permission denied**, **camera unavailable**, and **backend disconnected**
- **Uploaded Video Analysis**
  - Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` files (`POST /api/video/upload`)
  - Real-time YOLOv8 + ByteTrack + Virtual Line Crossing analysis streamed over WebSocket (`/ws/video/{video_id}`)
- **Full-body Entry/Exit Counting**
  - A person is counted only after their **entire body** is fully on the destination side of the virtual line
  - Walking onto the line and turning back in the middle is **not** counted as an entry or exit
  - Real-time updates for **TOTAL ENTERED**, **TOTAL EXITED**, and **CURRENTLY INSIDE**
  - Configurable vertical/horizontal virtual line position, direction inversion, confidence threshold, and max safe occupancy threshold

## Run Locally

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** (or **http://localhost:8000**) in Chrome or Edge.

## Cloud Deployment (Free Options)

Because **CONFINEGUARD AI** uses persistent WebSockets (`/ws/webcam`, `/ws/video/{video_id}`) and PyTorch + Ultralytics YOLOv8 + OpenCV (which exceed Vercel's 250 MB serverless bundle limit), use one of these free options:

1. **Hugging Face Spaces — Docker (Best Free Tier: 16 GB RAM, 2 vCPU, WebSockets + HTTPS included):**
   - Create a new Space on https://huggingface.co/new-space -> SDK: **Docker** -> Hardware: **CPU basic (free)**.
   - Set Space Variable `PORT=7860` (or add `app_port: 8000` in the Space `README.md` YAML header).
   - Push/upload `backend/`, `frontend/`, `Dockerfile`, `.dockerignore`, `requirements.txt`, and `yolov8n.pt`.
2. **Split Deployment (Vercel Free Frontend + Hugging Face Spaces Free Backend):**
   - Deploy `frontend/` to Vercel (using `frontend/vercel.json`) and host the Docker backend on Hugging Face Spaces.
   - Open `https://<your-vercel-app>/?backend=https://<your-hf-space>.hf.space`.
3. **Koyeb / Render / Fly.io (Docker):**
   - Uses the included `Dockerfile`, `.dockerignore`, and `render.yaml` (`uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`). Note: Render's 512 MB free RAM tier may be tight for PyTorch + YOLOv8 compared to Hugging Face Spaces' 16 GB free RAM.


