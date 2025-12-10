import cv2
import mediapipe as mp
from torchvision import transforms, models
import torch.nn as nn
import torch
from PIL import Image
import numpy as np
import os

# Optional: pin to a specific GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

mp_pose = mp.solutions.pose

# ----------------------------
# Load ResNet18 model
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 3)  # 3 classes: front/side/back
state = torch.load("head_orientation_resnet18_3_classes.pth", map_location=device)
model.load_state_dict(state)
model.eval()
model.to(device)

# ----------------------------
# Preprocessing (same as validation)
# ----------------------------
transform_val = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    # Using single-value mean/std to match your training script
    transforms.Normalize([0.5], [0.5])
])

labels = ["front", "side", "back"]  # keep the same class order used in training

def clip_box(x1, y1, x2, y2, w, h):
    """Clip a box to image bounds."""
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return x1, y1, x2, y2

def main(video_number):
    video_path = f"/data1/yasir/Data/Abnormal Behavior1/Abnormal Behavior/Safety Hazard/Looking Backward/Looking backward {video_number}.mp4"
    cap = cv2.VideoCapture(video_path)

    with mp_pose.Pose(static_image_mode=False,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        frame_count = 0
        i = 1
        frame_list = []
        front_count, side_count, back_count = 0, 0, 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_count % 15 == 0:
                # Left-half crop for speed (BGR)
                h_full, w_full, _ = frame_bgr.shape
                mid = w_full // 2
                left_half_bgr = frame_bgr[:, :mid]

                # For Mediapipe (expects RGB)
                left_half_rgb = cv2.cvtColor(left_half_bgr, cv2.COLOR_BGR2RGB)

                h, w, _ = left_half_rgb.shape
                results = pose.process(left_half_rgb)

                if results.pose_landmarks:
                    lm = results.pose_landmarks.landmark
                    # left shoulder = 11, right shoulder = 12
                    ls, rs = lm[11], lm[12]
                    neck_x = int(((ls.x + rs.x) / 2) * w)
                    neck_y = int(((ls.y + rs.y) / 2) * h)

                    shoulder_dist = int(abs(ls.x - rs.x) * w)
                    head_h = int(1.5 * shoulder_dist)
                    head_w = int(1.0 * shoulder_dist)

                    # Initial box around neck (in left-half coords)
                    x1 = neck_x - head_w // 2
                    x2 = neck_x + head_w // 2
                    y2 = neck_y + 20
                    y1 = neck_y - head_h

                    # Add small margin
                    x1 -= 20
                    y1 -= 20
                    x2 -= 20
                    y2 += 0  # keep as is

                    # Clip to bounds
                    x1, y1, x2, y2 = clip_box(x1, y1, x2, y2, w, h)

                    # Draw on the original full frame for visualization (shift x by nothing since we drew on left-half area)
                    cv2.rectangle(frame_bgr[:, :mid], (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Crop from RGB (to match training pipeline color order)
                    head_crop_rgb = left_half_rgb[y1:y2, x1:x2]

                    if head_crop_rgb.size > 0 and (y2 > y1) and (x2 > x1):
                        # PIL expects RGB
                        img = Image.fromarray(head_crop_rgb)
                        tensor = transform_val(img).unsqueeze(0).to(device)  # [1,3,128,128]

                        with torch.no_grad():
                            outputs = model(tensor)
                            _, pred = torch.max(outputs, 1)
                            pred_idx = pred.item()

                        if pred_idx == 0:
                            front_count += 1
                        elif pred_idx == 1:
                            side_count += 1
                        else:
                            back_count += 1

                        cv2.putText(frame_bgr[:, :mid], labels[pred_idx], (x1, max(0, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Save frame for later dumping
                frame_list.append(frame_bgr.copy())
                i += 1

            frame_count += 1

    cap.release()
    print(f"Video Number: {video_number}  Front: {front_count}, Side: {side_count}, Back: {back_count}")

    # Decide output folder
    if back_count >= 3:
        out_root = "/data1/yasir/Data/resnet18_3_clasess/Safety Hazard/"
    else:
        out_root = "/data1/yasir/Data/resnet18_3_clasess/False Positive"

    output_folder_path = os.path.join(out_root, os.path.splitext(os.path.basename(video_path))[0])
    os.makedirs(output_folder_path, exist_ok=True)

    for i, f in enumerate(frame_list):
        filename = os.path.join(output_folder_path, f"frame_{i}.jpg")
        cv2.imwrite(filename, f)

if __name__ == "__main__":
    for video_number in range(1, 7):
        main(video_number)
