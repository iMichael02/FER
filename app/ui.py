import base64, io, os
import requests, streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw

API = os.environ.get("FER_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Facial Expression Recognition", page_icon="🙂")
st.title("🙂 Facial Expression Recognition")
st.caption("Small CNN trained on FER2013 · FastAPI backend · ONNX Runtime on CPU")

fallback = st.sidebar.checkbox("Treat image as one face if none is detected", value=True,
                               help="Useful for pre-cropped faces such as FER2013 images.")
live_camera = components.declare_component("live_camera", path=os.path.join(os.path.dirname(__file__), "live"))


def on_frame():
    """Runs before the rerun, so the result reaches the component in that same run."""
    frame = st.session_state["live"]
    try:
        raw = base64.b64decode(frame["image"].split(",", 1)[1])
        r = requests.post(f"{API}/predict", files={"file": ("frame.jpg", raw)},
                          params={"fallback_whole_image": False}, timeout=10)
        r.raise_for_status()
        st.session_state["live_result"] = {"id": frame["id"], **r.json()}
    except requests.RequestException:
        st.session_state["live_result"] = {"id": frame["id"], "error": "API error, retrying…"}


@st.fragment  # each frame reruns only this block, not the uploads
def live_view():
    live_camera(result=st.session_state.get("live_result"), key="live", on_change=on_frame)


tab_live, tab_up = st.tabs(["🎥 Live camera", "🖼️ Upload"])
with tab_live:
    live_view()
with tab_up:
    ups = st.file_uploader("Upload one or more images", type=["jpg", "jpeg", "png"],
                           accept_multiple_files=True)
sources = ups
MAX_BATCH = 32
if len(sources) > MAX_BATCH:
    st.warning(f"Only the first {MAX_BATCH} images are processed.")
    sources = sources[:MAX_BATCH]

if sources:
    try:
        r = requests.post(f"{API}/predict_batch",
                          files=[("files", (s.name, s.getvalue())) for s in sources],
                          params={"fallback_whole_image": fallback}, timeout=120)
        r.raise_for_status()
        results = r.json()["results"]
    except requests.RequestException as e:
        st.error(f"API error: {e}")
        st.stop()

    for src, res in zip(sources, results):
        st.divider()
        st.markdown(f"**{res['filename']}**")
        if "error" in res:
            st.error(res["error"])
            continue
        img = Image.open(io.BytesIO(src.getvalue())).convert("RGB")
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
