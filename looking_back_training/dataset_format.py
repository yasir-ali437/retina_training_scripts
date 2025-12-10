import os
import shutil
import random

# Paths
input_root = "/data1/yasir/Data/Looking Back Crops 2 classes"   # folder containing front/, side/, back/
output_root = "/data1/yasir/Data/Looking Back Crops 2 classes Dataset"  # folder to save train/val splits
train_ratio = 0.8     # 80% train, 20% val

# Define train/val dirs
train_root = os.path.join(output_root, "train")
val_root = os.path.join(output_root, "val")

# Make output dirs
for split_root in [train_root, val_root]:
    for cls in ["front", "side", "back"]:
        os.makedirs(os.path.join(split_root, cls), exist_ok=True)

# Process each class folder
for cls in ["front", "side", "back"]:
    cls_path = os.path.join(input_root, cls)
    files = [f for f in os.listdir(cls_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(files)

    split_idx = int(len(files) * train_ratio)
    train_files = files[:split_idx]
    val_files = files[split_idx:]

    # Copy files
    for f in train_files:
        shutil.copy(os.path.join(cls_path, f), os.path.join(train_root, cls, f))
    for f in val_files:
        shutil.copy(os.path.join(cls_path, f), os.path.join(val_root, cls, f))

print("✅ Done! Dataset split into 'train' and 'val' folders.")
