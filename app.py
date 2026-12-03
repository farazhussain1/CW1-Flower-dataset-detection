"""
app.py - the flower detector as a small web service (REST API).

Instead of running a script on your own PC, any device on the network (a phone,
a farm camera, another server) can send a photo over HTTP and get back the flower
boxes as JSON. This is what you deploy on the OpenStack Ubuntu VM.

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000

Test (another terminal):
    curl http://localhost:8000/
    curl -F "file=@some_photo.jpg" http://localhost:8000/detect
Or open http://localhost:8000/docs in a browser for a clickable test page.
"""
import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from detect import DEFAULT_MODEL, DEFAULT_PROMPTS, DEFAULT_THRESHOLD, detect_flowers, load_detector

MODEL_NAME = os.environ.get("MODEL_NAME", DEFAULT_MODEL)
THRESHOLD = float(os.environ.get("THRESHOLD", DEFAULT_THRESHOLD))

app = FastAPI(title="Cantaloupe flower detector")
detector = load_detector(MODEL_NAME)  # loaded once when the server starts


@app.get("/")
def health():
    return {"status": "ok", "model": MODEL_NAME, "prompts": DEFAULT_PROMPTS, "threshold": THRESHOLD}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Upload a valid image file (jpg/png).")
    boxes = detect_flowers(detector, image, DEFAULT_PROMPTS, THRESHOLD)
    return {"filename": file.filename, "width": image.width, "height": image.height,
            "flower_count": len(boxes), "boxes": boxes}
