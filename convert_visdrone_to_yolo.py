import os
import cv2
import pandas as pd
from tqdm import tqdm

# YOUR dataset path
BASE_PATH = r"./VisDrone"

# Function to convert annotations to YOLO format
def convert_annotations(img_folder, ann_folder, save_folder):
    os.makedirs(save_folder, exist_ok=True)
    
    for file in tqdm(os.listdir(ann_folder)):
        if not file.endswith(".txt"):
            continue
        
        ann_path = os.path.join(ann_folder, file)
        img_path = os.path.join(img_folder, file.replace('.txt', '.jpg'))
        
        if not os.path.exists(img_path):
            continue
        
        img = cv2.imread(img_path)
        h, w, _ = img.shape
        
        df = pd.read_csv(ann_path, header=None)
        
        yolo_lines = []
        for _, row in df.iterrows():
            x, y, bbox_w, bbox_h, score, category, trunc, occ = row
            
            # Filter by class (1 = pedestrian)
            if int(category) != 1:
                continue
            
            # Convert to YOLO (normalized)
            x_center = (x + bbox_w / 2) / w
            y_center = (y + bbox_h / 2) / h
            bx = bbox_w / w
            by = bbox_h / h
            
            yolo_lines.append(f"0 {x_center} {y_center} {bx} {by}")
        
        # Save annotation file
        with open(os.path.join(save_folder, file), "w") as f:
            f.write("\n".join(yolo_lines))

# Convert train, val, test (test may be empty)
convert_annotations(
    os.path.join(BASE_PATH, "train/images"),
    os.path.join(BASE_PATH, "train/annotations"),
    os.path.join(BASE_PATH, "train/labels")
)

convert_annotations(
    os.path.join(BASE_PATH, "val/images"),
    os.path.join(BASE_PATH, "val/annotations"),
    os.path.join(BASE_PATH, "val/labels")
)

# Test has no labels, but we create an empty folder
os.makedirs(os.path.join(BASE_PATH, "test/labels"), exist_ok=True)

print("\nConversion Completed Successfully! 🎉")
