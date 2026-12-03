"""CONFINEGUARD AI — FastAPI Backend for Live Webcam & Uploaded Video Monitoring."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Dict
import uuid

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.detector import PersonTrackingSession, YoloPersonEngine, decode_jpeg_bytes

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = WORKSPACE_ROOT / "frontend"
UPLOAD_DIR = WORKSPACE_ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

engine: YoloPersonEngine | None = None
uploaded_videos: Dict[str, dict] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = YoloPersonEngine()
    yield
    # Cleanup temporary uploaded video files on shutdown
    for meta in list(uploaded_videos.values()):
        path = Path(meta["path"])
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass


app = FastAPI(
    title="CONFINEGUARD AI",
    description="Confined Space Entry/Exit & Occupancy Monitoring with YOLOv8 + ByteTrack",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_dashboard():
    return FileResponse(
        str(FRONTEND_DIR / "index.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/api/health")
async def health_check():
    if engine is None:
        raise HTTPException(status_code=503, detail="YOLO engine is still initializing")
    return {
        "status": "ok",
        "service": "CONFINEGUARD AI",
        "model": engine.model_name,
        "tracker": "WalkingPersonTracker",
    }


@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    if engine is None:
        raise HTTPException(status_code=503, detail="YOLO engine is not ready")

    filename = file.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}",
        )

    video_id = uuid.uuid4().hex
    dest_path = UPLOAD_DIR / f"{video_id}{ext}"

    size_bytes = 0
    with dest_path.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size_bytes += len(chunk)
            if size_bytes > 500 * 1024 * 1024:
                out.close()
                dest_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Video exceeds 500 MB limit")
            out.write(chunk)

    cap = cv2.VideoCapture(str(dest_path))
    if not cap.isOpened():
        cap.release()
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Unable to decode uploaded video file")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if width <= 0 or height <= 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Video stream contains no valid frames")

    meta = {
        "video_id": video_id,
        "filename": filename,
        "path": str(dest_path),
        "width": width,
        "height": height,
        "fps": round(fps, 2) if fps > 0 else 25.0,
        "total_frames": total_frames,
    }
    uploaded_videos[video_id] = meta
    return meta


@app.websocket("/ws/webcam")
async def webcam_ws(websocket: WebSocket):
    await websocket.accept()
    if engine is None:
        await websocket.send_json({"type": "error", "message": "YOLO detection engine is initializing."})
        await websocket.close(code=1013)
        return

    session = PersonTrackingSession(engine)

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = payload.get("type")
                if msg_type == "config":
                    session.update_settings(payload)
                    await websocket.send_json({"type": "stats", "stats": session.counter.snapshot()})
                elif msg_type == "reset":
                    session.reset()
                    await websocket.send_json({"type": "stats", "stats": session.counter.snapshot()})
                elif msg_type == "frame" and isinstance(payload.get("image"), str):
                    # Optional JSON base64 fallback
                    b64 = payload["image"].split(",", 1)[-1]
                    raw_bytes = base64.b64decode(b64)
                    frame = decode_jpeg_bytes(raw_bytes)
                    if frame is not None:
                        result = await asyncio.to_thread(session.process_frame, frame)
                        await websocket.send_json({"type": "detections", **result})

            elif message.get("bytes") is not None:
                frame = decode_jpeg_bytes(message["bytes"])
                if frame is None:
                    await websocket.send_json({"type": "error", "message": "Invalid JPEG webcam frame."})
                    continue

                result = await asyncio.to_thread(session.process_frame, frame)
                await websocket.send_json({"type": "detections", **result})

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[webcam_ws error] {exc!r}", flush=True)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass


@app.websocket("/ws/video/{video_id}")
async def video_ws(websocket: WebSocket, video_id: str):
    await websocket.accept()
    if engine is None:
        await websocket.send_json({"type": "error", "message": "YOLO detection engine is initializing."})
        await websocket.close(code=1013)
        return

    meta = uploaded_videos.get(video_id)
    if meta is None or not Path(meta["path"]).exists():
        await websocket.send_json({"type": "error", "message": "Uploaded video not found."})
        await websocket.close(code=1008)
        return

    session = PersonTrackingSession(engine)
    paused = False
    stopped = False

    async def control_listener():
        nonlocal paused, stopped
        try:
            while not stopped:
                text = await websocket.receive_text()
                payload = json.loads(text)
                msg_type = payload.get("type")
                if msg_type == "config":
                    session.update_settings(payload)
                    await websocket.send_json({"type": "stats", "stats": session.counter.snapshot()})
                elif msg_type == "reset":
                    session.reset()
                    await websocket.send_json({"type": "stats", "stats": session.counter.snapshot()})
                elif msg_type == "pause":
                    paused = True
                elif msg_type == "resume":
                    paused = False
                elif msg_type == "stop":
                    stopped = True
                    break
        except WebSocketDisconnect:
            stopped = True
        except Exception:
            stopped = True

    listener_task = asyncio.create_task(control_listener())
    cap = cv2.VideoCapture(meta["path"])

    try:
        target_fps = max(5.0, min(30.0, float(meta.get("fps") or 20.0)))
        frame_interval = 1.0 / target_fps
        frame_index = 0
        total_frames = int(meta.get("total_frames") or 0)

        while not stopped and cap.isOpened():
            if paused:
                await asyncio.sleep(0.08)
                continue

            loop_start = time.perf_counter()
            ok, frame = await asyncio.to_thread(cap.read)
            if not ok or frame is None:
                break

            frame_index += 1

            # Resize very large videos to max 960px wide for smooth real-time browser streaming
            h, w = frame.shape[:2]
            if w > 960:
                scale = 960.0 / w
                frame = cv2.resize(frame, (960, int(round(h * scale))))

            result = await asyncio.to_thread(session.process_frame, frame)
            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok_jpg:
                continue

            b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
            elapsed = time.perf_counter() - loop_start
            fps_now = 1.0 / max(0.001, elapsed)

            await websocket.send_json(
                {
                    "type": "video_frame",
                    "image": b64_img,
                    "frame_index": frame_index,
                    "total_frames": total_frames,
                    "fps": round(fps_now, 1),
                    **result,
                }
            )

            remaining = frame_interval - (time.perf_counter() - loop_start)
            if remaining > 0:
                await asyncio.sleep(remaining)

        if not stopped:
            await websocket.send_json({"type": "video_complete", "stats": session.counter.snapshot()})

    except WebSocketDisconnect:
        pass
    finally:
        stopped = True
        cap.release()
        listener_task.cancel()
