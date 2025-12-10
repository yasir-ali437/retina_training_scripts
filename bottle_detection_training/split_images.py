import os
import random
import shutil

def split_dataset(image_folder, train_folder, val_folder, split_ratio=0.8):
    # Ensure the train and val folders exist
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)

    # Get list of image files in the input folder
    image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    # Shuffle the image list for randomness
    random.shuffle(image_files)

    # Calculate the split index based on the split ratio
    split_index = int(len(image_files) * split_ratio)

    # Split the list into train and validation sets
    train_images = image_files[:split_index]
    val_images = image_files[split_index:]

    # Move the images to the respective folders
    for image in train_images:
        shutil.move(os.path.join(image_folder, image), os.path.join(train_folder, image))

    for image in val_images:
        shutil.move(os.path.join(image_folder, image), os.path.join(val_folder, image))

    print(f"Dataset split complete: {len(train_images)} images in the train folder, {len(val_images)} images in the val folder.")

# Example usage:
image_folder = "/home/yasir/retina/bottle_detection_training/output_frames"  # Folder containing images
train_folder = "./train"  # Folder where training images will be moved
val_folder = "./val"      # Folder where validation images will be moved

split_dataset(image_folder, train_folder, val_folder)
