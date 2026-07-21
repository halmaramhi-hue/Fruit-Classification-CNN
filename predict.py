import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

from model import FruitCNN

# Device
Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Classes
classes = ["Apple", "Cherry", "Tomato"]

# Create model
model = FruitCNN(num_classes=3)

# Load trained weights
model.load_state_dict(torch.load("model/model.pth", map_location=Device))

model.to(Device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor()
])

# Image path
image_path = "images/test.jpg"

# Read image
image = Image.open(image_path).convert("RGB")

# Prepare image
input_tensor = transform(image)
input_tensor = input_tensor.unsqueeze(0)
input_tensor = input_tensor.to(Device)

# Prediction
with torch.no_grad():
    outputs = model(input_tensor)
    _, predicted = torch.max(outputs, 1)

print("Prediction:", classes[predicted.item()])

# Display image
img = cv2.imread(image_path)
cv2.imshow("Input Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()~