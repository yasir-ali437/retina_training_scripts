import cv2
from ultralytics import YOLO
import os



def detect_persons(model, frame, conf_threshold=0.5):
    """
    Runs YOLO11 detection on the frame, returns annotated frame and detections for class "person".
    """
    results = model.predict(frame, conf=conf_threshold)  # run detection
    annotated = frame.copy()

    # Get image dimensions
    height, width, _ = frame.shape
    mid = width // 2

    print("Result: ", len(results))
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]
            conf = float(box.conf[0].item())

            # if conf > 0.75:
            xyxy = box.xyxy[0]  # top-left & bottom-right
            x1, y1, x2, y2 = map(int, xyxy.tolist())

            # ✅ Only keep boxes whose top-left corner is in mid-left region
            if x1 < mid:
                # draw rectangle
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # put label + confidence
                label = f"{class_name} {conf:.2f}"
                cv2.putText(annotated, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return annotated, results

def main():
    
    # Load YOLO11 model (you can pick another variant: tiny, small, etc.)
    model = YOLO("yolo11s_bottle.pt")  # use the nano version, change if needed
    # Open a video source (0 for webcam) or set path to video file / image
    video_path = "/data1/yasir/Data/Abnormal Behavior1/Abnormal Behavior/Safety Hazard/Eat & Drink/3 eat & drink.mp4"
    cap = cv2.VideoCapture(video_path)  # change to path e.g. "video.mp4" or image
    output_dir = "./output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        annotated_frame, detections = detect_persons(model,frame, conf_threshold=0.5)

        cv2.imwrite(f"{output_dir}/frame_{frame_count}.png", annotated_frame)
        frame_count+=1
        
  
    

    cap.release()

if __name__ == "__main__":
    main()
