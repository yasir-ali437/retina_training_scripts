from ultralytics import YOLO

# Load a pretrained YOLOv11 model (on COCO)
model = YOLO("yolo11s.pt")   # you can also try yolo11s.pt, yolo11m.pt for bigger models

# Train on your bottle dataset
model.train(
    data="data.yaml",   # path to dataset YAML
    epochs=50,            # increase if needed
    imgsz=640,            # input image size
    batch=16,             # adjust based on GPU memory
    name="hanging_material_yolo11",  # run name
    device=2
)
model.save("yolo11s_hanging_material.pt")
