from ultralytics import YOLO

# Load a pretrained YOLOv11 model (on COCO)
model = YOLO("yolo11s.pt")   # you can also try yolo11s.pt, yolo11m.pt for bigger models

# Train on your bottle dataset
model.train(
    data="data.yaml",   # path to dataset YAML
    epochs=100,            # increase if needed
    imgsz=640,            # input image size
    batch=16,             # adjust based on GPU memory
    name="hand_yolo11",  # run name
    device=2,
    hsv_h=0.03,
    hsv_s=0.6,
    hsv_v=0.5,
    degrees=5.0,
    translate=0.2,
    scale=0.1,
    fliplr=0.5,
    flipud=0.0
)


# hsv_h=0.03,
# hsv_s=0.6,
# hsv_v=0.5,
# degrees=10.0,
# translate=0.2,
# scale=0.1,
# fliplr=0.5,
# flipud=0.0