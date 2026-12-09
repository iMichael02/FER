import cv2, numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from . import inference

app = FastAPI(title="FER API", description="Facial expression recognition (FER2013, 7 classes)")


@app.get("/health")
def health():
    return {"status": "ok", "classes": inference.CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), fallback_whole_image: bool = True):
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return inference.predict(img, fallback_whole_image)
