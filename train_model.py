"""
train_model.py
---------------
This script fine-tunes a YOLOv8-pose model on the COCO 2017 keypoints dataset
(or any custom dataset in YOLO format).
"""

from ultralytics import YOLO
import os

def train_model(
    model_name="yolov8n-pose.pt",  # pre-trained YOLOv8 pose model
    data_dir="data/coco2017",      # dataset directory (COCO format)
    epochs=50,                     # training epochs
    batch_size=8,                  # adjust based on GPU memory
    imgsz=640                      # image size for training
):
    """
    Fine-tune YOLOv8 Pose model on COCO Keypoints dataset.
    """

    # Check if dataset exists
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset not found at {data_dir}. Please run prepare_coco_dataset.py first.")

    print(f"🚀 Starting training on dataset: {data_dir}")
    print(f"Using model: {model_name}")

    # Load YOLO model
    model = YOLO(model_name)

    # Train the model
    model.train(
        data="data/coco2017.yaml",  # Use YAML config file
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        workers=4,
        project="runs/train",
        name="human_body_parts_model",
        exist_ok=True
    )

    # Save trained model path
    trained_model_path = f"runs/train/human_body_parts_model/weights/best.pt"
    print(f"\n✅ Training completed! Best model saved at: {trained_model_path}")

    return trained_model_path


if __name__ == "__main__":
    # Example: Fine-tune YOLOv8n-pose on COCO dataset
    trained_model = train_model(
        model_name="yolov8n-pose.pt",  # can change to yolov8m-pose.pt or yolov8l-pose.pt
        data_dir="data/coco2017",
        epochs=50,
        batch_size=8,
        imgsz=640
    )
