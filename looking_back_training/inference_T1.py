import cv2
import mediapipe as mp
from torchvision import transforms, models
import torch.nn as nn
import torch
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use GPU 0
from PIL import Image
from insightface.app import FaceAnalysis

# Load model
model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = nn.Linear(model.last_channel,3)
model.load_state_dict(torch.load("head_orientation_model_3_classes.pth"))
model.eval()

# Same preprocessing as validation
transform_val = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

app = FaceAnalysis(name='buffalo_l')  # RetinaFace + ArcFace
app.prepare(ctx_id=0)  # GPU: 0, CPU: -1
    
def main(video_number):
    video_path = f"/data1/yasir/Data/Abnormal Behavior1/Abnormal Behavior/Safety Hazard/Looking Backward/Looking backward {video_number}.mp4"
    cap = cv2.VideoCapture(video_path)  # or your video path

    with mp_pose.Pose(static_image_mode=False, 
                    min_detection_confidence=0.5, 
                    min_tracking_confidence=0.5) as pose:
        frame_count=0
        i=1
        frame_list = []
        front_count, side_count, back_count = 0, 0, 0
        while True:
            ok, frame = cap.read()
            head_crop = None
            x1=y1=x2=y2=0
            if not ok:
                break
            
            if frame_count % 15 == 0:
            # Get image dimensions
                height, width, _ = frame.shape
                mid = width // 2

                left_half = frame[:, :mid]
                rgb = cv2.cvtColor(left_half, cv2.COLOR_BGR2RGB)
                
                faces = app.get(rgb)
                if len(faces) != 0:
                    for face in faces:
                        if float(face.det_score)>0.55: 
                            # Draw result
                            box = face.bbox.astype(int)
                            if box[0]<frame.shape[1]//2: # only consider faces in left half
                                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                                cv2.putText(frame, f"Face {face.det_score:0.3f}", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                boxA = (box[0],box[1], box[2], box[3])
                                head_crop = left_half[box[1]:box[3], box[0]:box[2]]
                                x1, y1, x2, y2 = boxA
                if head_crop is None:         
                    h, w, _ = left_half.shape
                    results = pose.process(rgb)
                    # print("Processing frame:", i)
                    if results.pose_landmarks:
                        lm = results.pose_landmarks.landmark
                        # left shoulder = 11, right shoulder = 12
                        ls, rs = lm[11], lm[12]
                        neck_x = int(((ls.x + rs.x) / 2) * w)
                        neck_y = int(((ls.y + rs.y) / 2) * h)

                        shoulder_dist = int(abs(ls.x - rs.x) * w)
                        head_h = int(1.5 * shoulder_dist)
                        head_w = int(1 * shoulder_dist)

                        x1 = max(neck_x - head_w//2, 0) - 20
                        x2 = min(neck_x + head_w//2, w-1) - 20
                        y2 = neck_y + 20
                        y1 = max(neck_y - head_h, 0) - 20

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                        head_crop = left_half[y1:y2, x1:x2]
                        
                if head_crop is not None:
                    # Predict on a new image
                    img = Image.fromarray(head_crop)
                    tensor = transform_val(img).unsqueeze(0)  # [1,3,128,128]

                    with torch.no_grad():
                        outputs = model(tensor)
                        _, pred = torch.max(outputs, 1)

                    labels = ["back", "front" ,"side"]
                    if pred.item() == 0:
                        back_count += 1
                    elif pred.item() == 1:
                        front_count += 1
                    else:
                        side_count += 1
                    # print("Prediction:", labels[pred.item()])
                    cv2.putText(frame, labels[pred.item()] , (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                        
                # cv2.imwrite(f"./images/HeadDetection{i}.png", frame)
                frame_list.append(frame.copy())
                i+=1
            frame_count+=1
                
    cap.release()
    print(f"Video Number: {video_number} Front: {front_count}, Side: {side_count}, Back: {back_count}")
    if back_count >= 3:
        output_folder_path = os.path.join( "/data1/yasir/Data/mobilenet_3_clasess/Safety Hazard",video_path.split('/')[-1].split('.')[0])
        if not os.path.isdir(output_folder_path):
            os.makedirs(output_folder_path)
        for i, f in enumerate(frame_list):
            filename = os.path.join(output_folder_path, f"frame_{i}.jpg")
            cv2.imwrite(filename, f)

    else:
        output_folder_path = os.path.join("/data1/yasir/Data/mobilenet_3_clasess/False Positive",video_path.split('/')[-1].split('.')[0])
        if not os.path.isdir(output_folder_path):
            os.makedirs(output_folder_path)
        for i, f in enumerate(frame_list):
            filename = os.path.join(output_folder_path, f"frame_{i}.jpg")
            cv2.imwrite(filename, f)
        

if __name__ == "__main__":
    for video_number in range(1, 7):
        main(video_number)