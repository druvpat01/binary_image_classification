import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image 

DEVICE =  torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["cat", "dog"]

# load model
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 1)
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model = model.to(DEVICE).eval()

# preprocessing image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        prob = torch.sigmoid(output).item()
    
    label = CLASSES[1] if prob > 0.5 else CLASSES[0]
    confidence = prob if prob > 0.5 else 1 - prob

    print(f"Prediction: {label} | {confidence * 100:.2f}% confidence")


predict_image("dog.jpg")