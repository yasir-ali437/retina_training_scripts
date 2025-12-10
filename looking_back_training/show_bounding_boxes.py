import cv2
import os

# Paths
images_path = "/data1/yasir/Data/Looking Back/front"   # folder with images
labels_path = "/data1/yasir/Data/Looking Back/front"   # folder with YOLO txt labels
output_path = "/data1/yasir/Data/Looking Back/front_with_labels"   # folder to save images with boxes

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
                for line in f.readlines():
                    cls, x_center, y_center, bw, bh = map(float, line.strip().split())

                    # Convert YOLO format (normalized) → pixel coordinates
                    x_center, y_center, bw, bh = (
                        x_center * w,
                        y_center * h,
                        bw * w,
                        bh * h,
                    )

                    x1 = int(x_center - bw / 2)
                    y1 = int(y_center - bh / 2)
                    x2 = int(x_center + bw / 2)
                    y2 = int(y_center + bh / 2)

                    # Draw rectangle + class label
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, str(int(cls)), (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Save output
        save_path = os.path.join(output_path, img_file)
        cv2.imwrite(save_path, img)

print("✅ Done! Images with bounding boxes saved in:", output_path)
