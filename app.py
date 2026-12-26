
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import cv2
import tempfile
import os

st.set_page_config(
    page_title="Traffic Sign Recognizer",
    page_icon="🚦",
    layout="centered"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f0f0f 0%, #1a1a2e 100%); }
    .title-box {
        text-align: center;
        padding: 2rem 1rem;
        background: linear-gradient(135deg, #16213e, #0f3460);
        border-radius: 20px;
        margin-bottom: 2rem;
        border: 1px solid #e94560;
    }
    .title-box h1 { color: #e94560; font-size: 2.2rem; font-weight: 800; margin: 0; }
    .title-box p { color: #a0a0b0; font-size: 1rem; margin: 0.5rem 0 0; }
    .result-box {
        background: linear-gradient(135deg, #16213e, #0f3460);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid #e94560;
        text-align: center;
        margin-top: 1rem;
    }
    .result-label { font-size: 2rem; font-weight: 800; color: #e94560; }
    .confidence-text { font-size: 1.1rem; color: #a0a0b0; margin-top: 0.3rem; }
    .prob-row { display: flex; align-items: center; margin: 6px 0; gap: 10px; }
    .prob-label { color: #a0a0b0; font-size: 0.85rem; width: 180px; text-align: right; }
    .prob-bar-bg { flex: 1; background: #1a1a2e; border-radius: 10px; height: 10px; overflow: hidden; }
    .prob-bar-fill { height: 10px; border-radius: 10px; background: linear-gradient(90deg, #e94560, #0f3460); }
    .prob-val { color: #ffffff; font-size: 0.8rem; width: 45px; }
    .live-badge {
        display: inline-block;
        background: #e94560;
        color: white;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.75rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "traffic_sign_model.h5"

MODEL_URL = "https://github.com/PreetiGautam23/Traffic_Sign_Recognition_System/releases/download/v1.0/traffic_sign_model.h5"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        import urllib.request
        st.info("Downloading trained model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    return keras.models.load_model(MODEL_PATH)

model = load_model()

train_classes = [
    "Give Way", "No Entry", "No Horn", "No Parking",
    "Pedestrian Crossing", "School Ahead", "Speed Limit 50",
    "Stop", "Turn Left", "Traffic Signal"
]

class_icons = {
    "Give Way": "⚠️", "No Entry": "⛔", "No Horn": "🔕",
    "No Parking": "🅿️", "Pedestrian Crossing": "🚶",
    "School Ahead": "🏫", "Speed Limit 50": "🚗",
    "Stop": "🛑", "Turn Left": "↩️", "Traffic Signal": "🚦"
}

st.markdown("""
<div class="title-box">
    <h1>🚦 Traffic Sign Recognizer</h1>
    <p>Real-Time Video-Based Traffic Sign Classification Using AI</p>
</div>
""", unsafe_allow_html=True)

mode = st.radio("Select Mode", ["📷 Real-Time Webcam", "🖼️ Upload Image", "🎥 Upload Video"], horizontal=True)

def predict(img):
    # FIX: use cv2.resize with INTER_AREA to match training preprocessing
    img_np = np.array(img.convert("RGB"))
    img_resized = cv2.resize(img_np, (64, 64), interpolation=cv2.INTER_AREA)
    img_array = img_resized.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array, verbose=0)
    label = train_classes[np.argmax(pred)]
    confidence = float(np.max(pred)) * 100
    return label, confidence, pred[0]

def show_results(label, confidence, pred):
    icon = class_icons.get(label, "🚦")
    st.markdown(f"""
    <div class="result-box">
        <div style="font-size:3rem;">{icon}</div>
        <div class="result-label">{label}</div>
        <div class="confidence-text">Confidence: {confidence:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br>**All Probabilities:**", unsafe_allow_html=True)
    sorted_indices = np.argsort(pred)[::-1]
    bars_html = ""
    for i in sorted_indices:
        prob = pred[i] * 100
        bars_html += f"""
        <div class="prob-row">
            <div class="prob-label">{train_classes[i]}</div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{prob}%;"></div>
            </div>
            <div class="prob-val">{prob:.1f}%</div>
        </div>"""
    st.markdown(bars_html, unsafe_allow_html=True)

if mode == "📷 Real-Time Webcam":
    st.markdown("<p style='color:#a0a0b0; text-align:center;'>Point your camera at a traffic sign</p>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("<span class='live-badge'>🔴 LIVE</span>", unsafe_allow_html=True)
        camera_image = st.camera_input("")
    with col2:
        if camera_image is not None:
            img = Image.open(camera_image).convert("RGB")
            label, confidence, pred = predict(img)
            show_results(label, confidence, pred)
        else:
            st.markdown("""
            <div style="text-align:center; padding:3rem 0; color:#a0a0b0;">
                <div style="font-size:3rem;">📷</div>
                <p>Allow camera access and point at a traffic sign</p>
            </div>
            """, unsafe_allow_html=True)

elif mode == "🖼️ Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            img = Image.open(uploaded_file).convert("RGB")
            st.image(img, caption="Uploaded Image", use_container_width=True)
        with col2:
            label, confidence, pred = predict(img)
            show_results(label, confidence, pred)

elif mode == "🎥 Upload Video":
    st.markdown("<p style='color:#a0a0b0; text-align:center;'>Upload a video and the model will classify traffic signs frame by frame</p>", unsafe_allow_html=True)

    video_file = st.file_uploader("Upload a video...", type=["mp4", "avi", "mov"])

    if video_file is not None:
        # Save uploaded video to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile.close()  # FIX: close before OpenCV opens it

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = max(int(cap.get(cv2.CAP_PROP_FPS)), 1)  # FIX: avoid divide-by-zero

        cap.release()  # FIX: release early; re-open inside button block

        st.info(f"Total Frames: {total_frames} | FPS: {fps}")

        # Controls
        frame_skip = st.slider("Process every N frames", 1, 30, 10)
        st.warning("Click 'Process Video' to start analysis")

        if st.button("▶ Process Video"):
            cap = cv2.VideoCapture(tfile.name)  # FIX: always start from frame 0
            progress = st.progress(0)
            status = st.empty()

            frame_count = 0
            processed = 0

            # Track best frame across entire video
            best_confidence = -1
            best_frame_rgb = None
            best_label = None
            best_pred = None
            best_frame_num = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                progress.progress(min(frame_count / total_frames, 1.0))

                if frame_count % frame_skip != 0:
                    continue

                # Convert frame to PIL
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)

                # Predict
                label, confidence, pred = predict(pil_img)

                status.markdown(f"<p style='color:#a0a0b0;'>Scanning frame {frame_count} of {total_frames} | Best so far: {best_label} ({best_confidence:.1f}%)</p>", unsafe_allow_html=True)
                processed += 1

                # Keep track of highest confidence frame
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_frame_rgb = frame_rgb.copy()
                    best_label = label
                    best_pred = pred.copy()
                    best_frame_num = frame_count

            cap.release()
            try:
                os.unlink(tfile.name)  # FIX: safe delete
            except Exception:
                pass
            progress.progress(1.0)

            # Show the single best frame
            if best_frame_rgb is not None:
                status.markdown(f"<p style='color:#1D9E75;'>✅ Done! Best frame found: Frame #{best_frame_num}</p>", unsafe_allow_html=True)

                icon = class_icons.get(best_label, "🚦")

                # Draw prediction on best frame
                display_frame = best_frame_rgb.copy()
                cv2.putText(display_frame, f"{best_label}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (233, 69, 96), 2)
                cv2.putText(display_frame, f"Conf: {best_confidence:.1f}%", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Frame #{best_frame_num}", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)

                col1, col2 = st.columns([1, 1])
                with col1:
                    st.image(display_frame, caption=f"Best Frame #{best_frame_num}", use_container_width=True)
                with col2:
                    show_results(best_label, best_confidence, best_pred)
            else:
                st.error("No frames were processed. Try reducing the frame skip value.")

st.markdown("""
<div style="text-align:center; margin-top:3rem; color:#444; font-size:0.8rem;">
    Built with TensorFlow & Streamlit | Real-Time Traffic Sign Classification
</div>
""", unsafe_allow_html=True)
