import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use GPU 0

# ----------------------------
# 1. Data transforms
# ----------------------------
transform_train = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

transform_val = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ----------------------------
# 2. Dataset & Dataloaders
# ----------------------------
train_data = datasets.ImageFolder("/data1/yasir/Data/Looking Back Crops 2 classes Dataset/train", transform=transform_train)
val_data   = datasets.ImageFolder("/data1/yasir/Data/Looking Back Crops 2 classes Dataset/val", transform=transform_val)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=32, shuffle=False)

# ----------------------------
# 3. Model (ResNet18 instead of MobileNetV2)
# ----------------------------
model = models.resnet18(pretrained=True)

# Replace the final fully connected layer with 3-class output
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, 2)

# Freeze feature extractor (optional – comment out if you want full fine-tuning)
for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():   # Unfreeze only the classifier head
    param.requires_grad = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# ----------------------------
# 4. Loss & Optimizer
# ----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ----------------------------
# 5. Training Loop
# ----------------------------
EPOCHS = 30
best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    train_acc = correct / total

    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    val_acc = val_correct / val_total

    print(f"Epoch {epoch+1}/{EPOCHS} "
          f"Train Loss: {train_loss:.4f} "
          f"Train Acc: {train_acc:.4f} "
          f"Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_acc:
        torch.save(model.state_dict(), "head_orientation_resnet18_2_classes.pth")
        best_acc = val_acc
        print("✅ Saved best model")

# ----------------------------
# 6. Final Evaluation Report
# ----------------------------
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=train_data.classes))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
