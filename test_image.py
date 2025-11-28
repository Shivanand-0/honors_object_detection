#
from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train6/weights/best.pt")
# model = YOLO("yolov8s.pt") 

img_path = "drone_humen.jpg"

results = model(img_path)
annotated = results[0].plot()

# Save output because headless cannot show windows
cv2.imwrite("op_drone_humen.jpg", annotated)

print("Saved output image as output.jpg")

# /home/ubuntuxsvont/project/ml/honors/DroneHumanDetection/drone_humen.jpg