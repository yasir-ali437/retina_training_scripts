import cv2
import os

# Paths
images_path = "/data1/yasir/Data/Looking Back/back"   # folder with images
labels_path = "/data1/yasir/Data/Looking Back/back"   # folder with YOLO txt labels
output_path = "/data1/yasir/Data/Looking Back Crops 2 classes/back"    # folder to save cropped boxes

os.makedirs(output_path, exist_ok=True)

# Get all images
for img_file in os.listdir(images_path):
    if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(images_path, img_file)
        label_path = os.path.join(labels_path, os.path.splitext(img_file)[0] + ".txt")

        # Read image
        img = cv2.imread(img_path)
        h, w, _ = img.shape

        # If label file exists
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for i, line in enumerate(f.readlines()):
                    cls, x_center, y_center, bw, bh = map(float, line.strip().split())

                    # Convert YOLO format (normalized) → pixel coordinates
                    x_center, y_center, bw, bh = (
                        x_center * w,
                        y_center * h,
                        bw * w,
                        bh * h,
                    )

                    x1 = max(int(x_center - bw / 2), 0)
                    y1 = max(int(y_center - bh / 2), 0)
                    x2 = min(int(x_center + bw / 2), w - 1)
                    y2 = min(int(y_center + bh / 2), h - 1)

                    # Crop the bounding box
                    crop = img[y1:y2, x1:x2]

                    # Save cropped image with class and index in filename
                    save_name = f"{os.path.splitext(img_file)[0]}_cls{int(cls)}_{i}.jpg"
                    save_path = os.path.join(output_path, save_name)
                    cv2.imwrite(save_path, crop)

print("✅ Done! Cropped bounding boxes saved in:", output_path)
