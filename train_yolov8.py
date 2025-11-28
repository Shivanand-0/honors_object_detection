from ultralytics import YOLO

# Load a pretrained YOLOv8s model
model = YOLO('yolov8s.pt')

# Train the model
model.train(data='visdrone_human.yaml', epochs=30, imgsz=640, batch=16)
