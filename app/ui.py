import io, os
import requests, streamlit as st
from PIL import Image, ImageDraw

API = os.environ.get("FER_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Facial Expression Recognition", page_icon="🙂")
st.title("🙂 Facial Expression Recognition")
st.caption("Small CNN trained on FER2013 · FastAPI backend · ONNX Runtime on CPU")

fallback = st.sidebar.checkbox("Treat image as one face if none is detected", value=True,
                               help="Useful for pre-cropped faces such as FER2013 images.")
tab_cam, tab_up = st.tabs(["📷 Camera", "🖼️ Upload"])
with tab_cam:
    cam = st.camera_input("Take a photo")
with tab_up:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
src = cam or up

if src:
    raw = src.getvalue()
    try:
        r = requests.post(f"{API}/predict", files={"file": ("img", raw)},
                          params={"fallback_whole_image": fallback}, timeout=30)
        r.raise_for_status()
        res = r.json()
    except requests.RequestException as e:
        st.error(f"API error: {e}")
        st.stop()

    img = Image.open(io.BytesIO(raw)).convert("RGB")
    draw = ImageDraw.Draw(img)
    for f in res["faces"]:
        x, y, w, h = f["box"]
        draw.rectangle([x, y, x + w, y + h], outline="lime", width=max(2, img.width // 200))
        draw.text((x + 4, y + 4), f["emotion"], fill="lime")
    st.image(img, use_container_width=True)

    if not res["faces"]:
        st.warning("No face detected. Try a clearer, front-facing photo.")
    elif not res["face_detected"]:
        st.info("No face detected; classified the whole image as a single face.")
    for i, f in enumerate(res["faces"], 1):
        st.subheader(f"Face {i}: {f['emotion']} ({f['probabilities'][f['emotion']]:.0%})")
        st.bar_chart(f["probabilities"])
