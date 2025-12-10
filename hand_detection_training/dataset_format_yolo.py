import os
import shutil
import random

# --- Configure paths ---
source_images = "/data1/yasir/Data/Eat_Drink_Raw_Data_Filtered"
source_labels = "/data1/yasir/Data/Eat_Drink_Raw_Data_Filtered" 
output_dir = "/data1/yasir/Data/Eat_Drink_Dataset_Filtered"                  # destination dataset folder
train_ratio = 0.8                       # 80% train, 20% val

# --- Create YOLO folder structure ---
for split in ['train', 'val']:
    os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)

# --- Get list of all image files ---
images = [f for f in os.listdir(source_images) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
random.shuffle(images)

# --- Split into train and val ---
split_index = int(len(images) * train_ratio)
train_images = images[:split_index]
val_images = images[split_index:]

def move_files(file_list, split_name):
    for img_file in file_list:
        base_name = os.path.splitext(img_file)[0]
        label_file = base_name + ".txt"

        # Source paths
        img_src = os.path.join(source_images, img_file)
        label_src = os.path.join(source_labels, label_file)

        # Destination paths
        img_dst = os.path.join(output_dir, split_name, "images", img_file)
        label_dst = os.path.join(output_dir, split_name, "labels", label_file)

        # Move files if they exist
        if os.path.exists(img_src):
            shutil.copy(img_src, img_dst)
        if os.path.exists(label_src):
            shutil.copy(label_src, label_dst)
        else:
            print(f"⚠️ Warning: Label missing for {img_file}")

# --- Organize ---
move_files(train_images, "train")
move_files(val_images, "val")

print(f"✅ Dataset reorganized into YOLO format in '{output_dir}'")
