import os
import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FruitCNN

# Dataset paths
train_Path = "dataset/train"
test_Path = "dataset/test"

# Training settings
batch_size = 64
Epochs = 10
Learning_rate = 0.001

# Device
Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {Device}")

# Image transforms
transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor()
])

# Load training dataset
train_dataset = datasets.ImageFolder(
    root=train_Path,
    transform=transform
)

# Load testing dataset
test_dataset = datasets.ImageFolder(
    root=test_Path,
    transform=transform
)

# Data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

# Dataset information
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", train_dataset.classes)

# Create model
model = FruitCNN(num_classes=3).to(Device)

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=Learning_rate)

# ==========================
# Training Loop
# ==========================
for batch_idx, (images, Labels) in enumerate(train_loader):

    running_Loss=0
    images = images.to(Device)
    Labels = Labels.to(Device)

    optimizer.zero_grad()

    outputs = model(images)

    loss = criterion(outputs, Labels)

    loss.backward()

    optimizer.step()

    running_Loss += loss.item()

    if batch_idx % 100 == 0:
        print(f"Epoch {Epochs+1}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")

# ==========================
# Save model
# ==========================
torch.save(model.state_dict(), "model/model.pth")

print("Model saved successfully!")