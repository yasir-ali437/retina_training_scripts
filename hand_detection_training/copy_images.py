import shutil
import os

# Define the source and destination folders
source_folder = '/home/yasir/retina/hand_detection_training/val'
destination_folder = '/data1/yasir/Data/Hand_Dataset_Raw/val/images'

# Check if destination folder exists, if not create it
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)

# Loop through all files in the source folder
for filename in os.listdir(source_folder):
    # Create full path to the file
    source_file = os.path.join(source_folder, filename)
    
    # Check if it is a file (not a subfolder)
    if os.path.isfile(source_file):
        # Copy file to destination folder
        shutil.copy(source_file, destination_folder)

print("All files have been copied.")
