---
title: Facial Expression Recognition
emoji: 🙂
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Facial Expression Recognition (FER2013)

Small CNN (~1.2M params) trained on FER2013 (7 classes: angry, disgust, fear, happy, neutral, sad, surprise),
exported to ONNX and served with **FastAPI** + **Streamlit** in a single **Docker** image.

- `train.py` – trains the model on `data/{train,test}/<class>/*.jpg`, exports `models/fer_cnn.onnx` (+ `.json` metrics)
- `app/api.py` – FastAPI: `GET /health`, `POST /predict` (multipart `file`), `POST /predict_batch` (repeated `files`, up to 32)
- `app/ui.py` – Streamlit UI (real-time webcam via `app/live/index.html`, or image upload) that calls the API
- `start.sh` – runs uvicorn on 127.0.0.1:8000 and Streamlit on 0.0.0.0:7860 (the only port a Space exposes)

## Run locally
```bash
docker build -t fer .
docker run --rm -p 7860:7860 fer      # open http://localhost:7860
curl -F file=@face.jpg http://localhost:7860/...   # API is internal; for direct access add -p 8000:8000 and edit start.sh host to 0.0.0.0
```

## Retrain
Training dependencies are intentionally **not** in `requirements.txt` (the deployed app only needs
`onnxruntime`, which keeps the image small). Install them yourself before running `train.py`:
```bash
pip install torch opencv-python-headless numpy onnx onnxscript
python train.py --data data --epochs 40 --out models/fer_cnn.onnx
```

## Deploy to Render
1. Dashboard → **New → Web Service**, connect the GitHub repository, branch `main`.
2. Language **Docker** (the `Dockerfile` is picked up), instance type **Free**.
3. Set **Health Check Path** to `/_stcore/health`. No environment variables are needed: `start.sh` uses Render's `PORT`.
4. The model is stored with Git LFS. If startup fails while loading `fer_cnn.onnx`, check that the build got the real file and not the LFS pointer.

Free instances spin down after 15 minutes without traffic and take about a minute to wake, so open the page before a demo.

## Deploy to Hugging Face
Create a Space with SDK **Docker**, then push this folder (without `data/`, see `.dockerignore`;
add a `.gitignore` for `data/` and `archive.zip`). The YAML header above configures the Space.

## Limitations
FER2013 is 48x48 grayscale with noisy labels; expect roughly 60–70% accuracy for models of this size, and
lower on real webcam photos (lighting, pose and the Haar face detector all matter). Fear/sad/surprise are the hardest classes.
