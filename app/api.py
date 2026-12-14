import cv2, numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from . import inference

app = FastAPI(title="FER API", description="Facial expression recognition (FER2013, 7 classes)")

MAX_BATCH = 32  # bounds memory use on small instances


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None


@app.get("/health")
def health():
    return {"status": "ok", "classes": inference.CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), fallback_whole_image: bool = True):
    img = decode(await file.read())
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return inference.predict(img, fallback_whole_image)


@app.post("/predict_batch")
def predict_batch(files: list[UploadFile] = File(...), fallback_whole_image: bool = True):
    """Results are returned in upload order. An unreadable file gets an "error" entry
    instead of failing the whole batch."""
    if len(files) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"At most {MAX_BATCH} images per request")
    images = [decode(f.file.read()) for f in files]
    predictions = iter(inference.predict_batch([i for i in images if i is not None], fallback_whole_image))
    return {"results": [
        {"filename": f.filename, **next(predictions)} if img is not None
        else {"filename": f.filename, "error": "Could not decode image"}
        for f, img in zip(files, images)]}
