import cv2
import os

def extract_frames(video_names, input_folder, output_folder, frame_interval=30):
    """
    Extract frames every `frame_interval` from each video and save to the output folder.
    
    :param video_names: List of video file names to process.
    :param input_folder: Directory where the video files are stored.
    :param output_folder: Directory to save the extracted frames.
    :param frame_interval: Interval at which frames should be extracted (e.g., every 15th frame).
    """
    # Ensure the output folder exists
    os.makedirs(output_folder, exist_ok=True)

    for video_name in video_names:
        video_path = os.path.join(input_folder, video_name)
        list_content = os.listdir(video_path)
        index = next((i for i, item in enumerate(list_content) if item.endswith(".mp4")), -1)
        alert_path = os.path.join(video_path, list_content[index])
        # Check if the video file exists
        if not os.path.exists(alert_path):
            print(f"Video {video_name} does not exist. Skipping...")
            continue

        # Open the video file
        cap = cv2.VideoCapture(alert_path)
        
        # Check if video opened successfully
        if not cap.isOpened():
            print(f"Failed to open video {video_name}. Skipping...")
            continue
        
        frame_count = 0
        extracted_frame_count = 0
        
        # Loop through the video frames
        while True:
            ret, frame = cap.read()
            
            if not ret:  # If frame read is unsuccessful, end of video
                break
            
            frame_count += 1
            
            # Extract every `frame_interval`-th frame
            if frame_count % frame_interval == 0:
                output_frame_name = f"{os.path.splitext(video_name)[0]}_frame_{extracted_frame_count}_{extracted_frame_count}.jpg"
                output_frame_path = os.path.join(output_folder, output_frame_name)
                
                # Save the extracted frame
                cv2.imwrite(output_frame_path, frame)
                extracted_frame_count += 1

        # Release video capture object
        cap.release()
        print(f"Extracted {extracted_frame_count} frames from {video_name}.")

# Example usage:
video_names = ['5836352', '5836777', '5836884', '5837495', '5837716', '5838213', 
                  '5838328', '5838459', '5839332', '5841323', '5843292',
                  '5843511', '5844195', '5845160']
  # List of video names to process
input_folder = "/data1/yasir/Data/Abnormal Alerts/2025-10-22"  # Folder where the videos are located
output_folder = "output_frames"  # Folder to save extracted frames

extract_frames(video_names, input_folder, output_folder)
