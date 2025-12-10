from ultralytics import YOLO  # Make sure you have ultralytics installed (pip install ultralytics)

# Load YOLOv11 (pretrained on COCO)
yolo_model = YOLO("/home/yasir/retina/bottle_detection_training/runs/detect/bottle_yolo11/weights/best.pt")  # you can use yolov11s.pt or bigger versions

#/data1/yasir/Data/Abnormal Alerts/2025-10-07/5347630/5347630_20251007_095238_video.mp4
# Run predictions on test set
results = yolo_model.predict(
    source="//data1/yasir/Data/Abnormal Alerts/2025-10-22/5839332/5839332_20251022_092610_video.mp4",
    save=True,
    imgsz=640,
    conf=0.5
)

# Loop through the results and print bounding box sizes
for result in results:
    # For each frame, the result has box information
    for box in result.boxes.data:  # Loop over the detected boxes
        x1, y1, x2, y2 = box[:4]  # Extract bounding box coordinates
        width = x2 - x1  # Calculate width of the bounding box
        height = y2 - y1  # Calculate height of the bounding box
        
        # Print the width and height of the detected bounding box
        print(f"Bounding box size: Width = {width}, Height = {height}, Area = {width * height}")