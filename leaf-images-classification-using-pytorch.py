import os
import random
import pathlib
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torchvision.models import resnet18
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt

# Set dataset path
data_dir = pathlib.Path("./dataset")

# Define classes and labels
imgClass = ['Apta', 'Indian Rubber Tree', 'Karanj', 'Kashid', 'Nilgiri',  'Pimpal', 'Sita Ashok', 'Sonmohar', 'Vad', 'Vilayati Chinch']
imgLabel = {cls: idx for idx, cls in enumerate(imgClass)}

# Gather all image paths
imgPaths = []
labels = []
for cls in imgClass:
    folder = os.path.join(data_dir, cls)
    for fname in os.listdir(folder):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            fpath = os.path.join(folder, fname)
            try:
                with Image.open(fpath) as img:
                    img.verify()
                    imgPaths.append(fpath)
                    labels.append(imgLabel[cls])
            except:
                pass

# Split using sklearn to preserve class distribution
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    imgPaths, labels, test_size=0.3, stratify=labels, random_state=42)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42)

# Define improved image transformations
transformations = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Custom dataset
class imgDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

# Load datasets
train_ds = DataLoader(imgDataset(train_paths, train_labels, transformations), batch_size=32, shuffle=True)
val_ds = DataLoader(imgDataset(val_paths, val_labels, transformations), batch_size=32, shuffle=True)
test_ds = DataLoader(imgDataset(test_paths, test_labels, transformations), batch_size=32, shuffle=True)

# Use a pretrained ResNet18 model
model = resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 10)

# Train and evaluate functions
def train(model, loader, optimizer, loss_fn):
    model.train()
    total_loss, total_correct = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(imgs)
        loss = loss_fn(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_correct += (output.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), total_correct / len(loader.dataset)

def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss, total_correct = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            output = model(imgs)
            loss = loss_fn(output, labels)
            total_loss += loss.item() * labels.size(0)
            total_correct += (output.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), total_correct / len(loader.dataset)

# Initialize model and training settings
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
optimizer = Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

# Initialize lists to store loss and accuracy for plotting
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

# Training loop
epochs = 40
best_val_acc = 0.0
for epoch in range(epochs):
    train_loss, train_acc = train(model, train_ds, optimizer, loss_fn)
    val_loss, val_acc = evaluate(model, val_ds, loss_fn)
    scheduler.step()
    
    # Store values for plotting
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)
    
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_leaf_cnn_model.pt")
        print("Model saved!")

# Final evaluation on test set
model.load_state_dict(torch.load("best_leaf_cnn_model.pt"))
test_loss, test_acc = evaluate(model, test_ds, loss_fn)
print(f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}")

# Plot training and validation accuracy
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), train_accuracies, label='Train Accuracy')
plt.plot(range(epochs), val_accuracies, label='Val Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

# Plot training and validation loss
plt.subplot(1, 2, 2)
plt.plot(range(epochs), train_losses, label='Train Loss')
plt.plot(range(epochs), val_losses, label='Val Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.tight_layout()
plt.show()
