"""
web/web_app.py - browser upload page for the flower detector.

SEPARATE from the main project: it only *imports* detect.py, it does not change it.
(app.py, the plain REST API, still works exactly as before.)

Run from the project root (the folder that contains detect.py):
    uvicorn web.web_app:app --host 127.0.0.1 --port 8001
Then open http://127.0.0.1:8001/ and upload photos.

Settings (optional environment variables): MODEL_NAME, THRESHOLD, MAX_UPLOAD_MB, MAX_SIDE.
"""
import io
import os
import sys
import threading

# make `import detect` work whether or not uvicorn put the project root on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from detect import DEFAULT_MODEL, DEFAULT_PROMPTS, DEFAULT_THRESHOLD, detect_flowers, load_detector

MODEL_NAME = os.environ.get("MODEL_NAME", DEFAULT_MODEL)
THRESHOLD = float(os.environ.get("THRESHOLD", DEFAULT_THRESHOLD))
MAX_UPLOAD_BYTES = int(float(os.environ.get("MAX_UPLOAD_MB", 15)) * 1024 * 1024)
MAX_SIDE = int(os.environ.get("MAX_SIDE", 1600))  # phone photos are huge; shrink before detecting

HERE = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Cantaloupe flower detector - web page")
detector = load_detector(MODEL_NAME)  # loaded once at startup
_model_lock = threading.Lock()        # the model handles one image at a time


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "prompts": DEFAULT_PROMPTS, "threshold": THRESHOLD}


# Plain `def` (not `async def`): FastAPI runs it in a worker thread, so a slow
# detection does not freeze the server (and the page) for everybody else.
@app.post("/detect")
def detect(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB).")
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Upload a valid image file (jpg/png).")

    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))  # keeps aspect ratio

    with _model_lock:
        boxes = detect_flowers(detector, image, DEFAULT_PROMPTS, THRESHOLD)

    # boxes are in the coordinates of the (possibly shrunk) image whose size is returned here
    return {"filename": file.filename, "width": image.width, "height": image.height,
            "flower_count": len(boxes), "boxes": boxes}
