import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image


st.set_page_config(page_title="Human Body Part Recognition", layout="centered")

st.title("🎥 Live Human & Body Part Recognition")
st.write("Use your webcam or upload a video to detect humans and body parts in real time!")

# Load YOLOv8-pose model (cache for performance)
@st.cache_resource
def load_model():
    return YOLO("yolov8x-pose.pt")  # or yolov8n-pose.pt for smaller/faster model

model = load_model()

# Choose input source
input_option = st.radio("Select input source:", ["Upload Image", "Upload Video", "Webcam"])

if input_option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(image_rgb, caption="Uploaded Image", use_column_width=True)

        with st.spinner("Detecting humans and body parts..."):
            results = model(image_rgb)
            annotated_image = results[0].plot()
            annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

        st.image(annotated_image_rgb, caption="Detection Result", use_column_width=True)

elif input_option == "Upload Video":
    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])
    if uploaded_file is not None:
        tfile = "input_video.mp4"
        with open(tfile, "wb") as f:
            f.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame)
            annotated_frame = results[0].plot()
            annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            stframe.image(annotated_frame_rgb, channels="RGB", use_column_width=True)

        cap.release()

elif input_option == "Webcam":
    st.write("Click 'Start Webcam' and allow access to your camera")
    run_webcam = st.button("Start Webcam")

    if run_webcam:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame)
            annotated_frame = results[0].plot()
            annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            stframe.image(annotated_frame_rgb, channels="RGB", use_column_width=True)

        cap.release()
