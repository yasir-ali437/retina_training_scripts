from ultralytics import YOLO  # Make sure you have ultralytics installed (pip install ultralytics)

# Load YOLOv11 (pretrained on COCO)
yolo_model = YOLO("/home/yasir/retina/bottle_detection_training/runs/detect/bottle_yolo11/weights/best.pt")  # you can use yolov11s.pt or bigger versions

# Run predictions on test set
results = yolo_model.predict(
    source="/data1/yasir/Data/Abnormal Behavior1/Abnormal Behavior/Safety Hazard/Eat & Drink/3 eat & drink.mp4",
    save=True,
    imgsz=640,
    conf=0.25
)