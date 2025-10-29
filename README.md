# Human Body Part Recognition (Streamlit + YOLOv8 Pose)

A Streamlit app that detects humans and body parts (pose keypoints) using Ultralytics YOLOv8 pose models.

## Features
- Upload image or video and get detections overlaid
- Optional local webcam mode (for local runs only)

## Important Notes
- The model `yolov8x-pose.pt` is auto-downloaded by Ultralytics on first run.
- Webcam mode requires access to a local camera and generally will not work on Streamlit Cloud. Use image/video upload there.

## Local Setup
```bash
# (Optional) create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate  # Windows PowerShell

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (see steps below).
2. On Streamlit Community Cloud, create a new app and point it to `app.py`.
3. The app will build using `requirements.txt` automatically.

## Deploy to GitHub (quick steps)
1. Create a new empty repo on GitHub (no README/license/ignore).
2. In this project folder, run:
```bash
git init -b main
git add .
git commit -m "Initial commit: Streamlit YOLOv8 pose app"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

## Tech
- Streamlit
- Ultralytics YOLOv8 (pose)
- OpenCV (headless)
- NumPy, Pillow
