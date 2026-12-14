"""ONNX inference + OpenCV face detection, shared by the API."""
import json, os
import cv2, numpy as np, onnxruntime as ort

MODEL_PATH = os.environ.get("FER_MODEL", os.path.join(os.path.dirname(__file__), "..", "models", "fer_cnn.onnx"))
CLASSES = json.load(open(os.path.splitext(MODEL_PATH)[0] + ".json"))["classes"]

_session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
_detector = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def detect_faces(gray):
    faces = _detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [tuple(int(v) for v in f) for f in faces]


def classify(crops):
    """crops: list of 2-D uint8 grayscale arrays -> (n, 7) probabilities."""
    batch = np.stack([cv2.resize(c, (48, 48), interpolation=cv2.INTER_AREA) for c in crops])
    x = ((batch.astype(np.float32) / 255 - 0.5) / 0.5)[:, None]
    return _softmax(_session.run(None, {"input": x})[0])


def predict_batch(images_bgr, fallback_whole_image=True):
    """Detect faces in every image, then classify all crops in a single model run.
    If an image has no detected face, optionally treat the whole image as one face crop
    (useful for already-cropped inputs like FER2013 images)."""
    results, crops = [], []
    for image in images_bgr:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = detect_faces(gray)
        detected = bool(boxes)
        if not boxes and fallback_whole_image:
            h, w = gray.shape
            boxes = [(0, 0, w, h)]
        # resize here so full-size crops are not all held in memory until the model runs
        crops += [cv2.resize(gray[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
                  for x, y, w, h in boxes]
        results.append({"faces": [{"box": list(b)} for b in boxes], "face_detected": detected})
    if crops:
        faces = (f for r in results for f in r["faces"])
        for face, p in zip(faces, classify(crops)):
            face["emotion"] = CLASSES[int(p.argmax())]
            face["probabilities"] = {c: round(float(v), 4) for c, v in zip(CLASSES, p)}
    return results


def predict(image_bgr, fallback_whole_image=True):
    return predict_batch([image_bgr], fallback_whole_image)[0]
