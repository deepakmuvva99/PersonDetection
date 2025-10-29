# detect_image.py
from ultralytics import YOLO
import cv2

# Load pretrained YOLOv8 pose model (auto-downloads if not found)
model = YOLO("yolov8x-pose.pt")

# Path to your test image
image_path = "data/images/test3.jpg"  # replace with your image path

# Run detection
results = model(image_path)

# Show the result with keypoints and bounding boxes
annotated_image = results[0].plot()

# Display result using OpenCV
cv2.imshow("Human Body Part Recognition", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Optional: Save the output
cv2.imwrite("output_image.jpg", annotated_image)
print("✅ Detection complete. Output saved as output_image.jpg")
