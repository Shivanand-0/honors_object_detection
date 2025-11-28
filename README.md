# Drone Human Detection using YOLOv8 + OpenCV

This project detects humans in aerial drone images using the VisDrone dataset, YOLOv8, and OpenCV.
The workflow covers everything from dataset preparation → preprocessing → YOLO training → model testing.

<hr>
### 📌 Tools & Technologies Used

- Python 3.10+
- YOLOv8 (Ultralytics)
- OpenCV (headless)
- VisDrone2019 dataset
- Ubuntu / VS Code
- Git & GitHub


<hr>

### 🗂 1. Dataset Selection — VisDrone

We selected the VisDrone2019-DET dataset because:

- It contains drone-captured images (aerial perspective)
- Includes multiple object classes such as pedestrians, people, cars, vans, trucks, etc.
- Ideal for human detection in drone scenarios

##### Downloaded folders:
```
VisDrone2019-DET-train
VisDrone2019-DET-val
VisDrone2019-DET-test-dev
```
##### Project folder structure:
```
DroneHumanDetection/
└── VisDrone/
    ├── train/
    │   ├── annotations/
    │   ├── images/
    ├── val/
    │   ├── annotations/
    │   ├── images/
    ├── test/
        ├── annotations/
        ├── images/

```

### 🔄 2. Dataset Conversion (VisDrone → YOLO format)

VisDrone uses its own annotation format, which is not directly usable by YOLO.
So we used a Python script to convert:

- From: .txt VisDrone format
- To: YOLO annotation format (class x_center y_center width height)
```
convert_visdrone_to_yolo.py
```
This created new folders:
```
train/
 ├── images/
 ├── annotations/
 └── labels/   ✔ YOLO labels

val/
 ├── images/
 ├── annotations/
 └── labels/   ✔ YOLO labels

test/
 ├── images/
 └── labels/   (empty or few)
```
We kept only the **"human"** class for detection, ignoring all other classes like cars, trucks, etc.

<hr>

### 📁 3. YOLO Dataset YAML

```visdrone_human.yaml``` file was created for YOLOv8:
```
train: ./VisDrone/train/images
val: ./VisDrone/val/images

names:
  0: human

```
This tells YOLO where training/validation images are located and defines only one class: human.

<hr>

### 🤖 4. Model Selection — YOLOv8

We decided to use YOLOv8 because:

- Faster and more accurate than YOLOv5
- Supports simple Python API (model.train())
- Built-in features like auto-augmentation, amp training, quantization, etc.

Two models were trained:

- yolov11n (nano – fastest, lower accuracy)
- yolov8s (small – balanced tradeoff)

<hr>

### 🏋️ 5. Training YOLOv8
```
train_yolov8.py
```
Output was created inside:

```
runs/
└── train5/
     ├── weights/
     │    ├── best.pt   ✔ final best model
     │    └── last.pt
     ├── results.png
     ├── confusion_matrix.png
     ├── labels.jpg
```
**best.pt** is the model we use for testing.

<hr>

### 🧪 6. Testing YOLO Model on an Image

Since Ubuntu server lacks GUI support (Qt), OpenCV could not use imshow().
So we switched to opencv-python-headless, and saved outputs instead of showing them.
```
test_image.py
```
Result:

A file named output.jpg is generated with bounding boxes (if the model detected humans).


<hr>

### ✅ 7. Final Output

A trained YOLOv8 model (best.pt) that detects humans from drone images, tested on individual images and videos.
























