import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms 
from torch.utils.data import DataLoader
import copy


# Configuration 
DATA_DIR = "data"
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE =  1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Data Transformation
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((244, 244)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],     # mean for RGB channles
                             [0.229, 0.224, 0.225])     # std deviation for RGB channles
    ]),
    "val": transforms.Compose([
        transforms.Resize((244, 244)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],     
                             [0.229, 0.224, 0.225])
    ]) 
}

image_datasets = {
    x: datasets.ImageFolder(f"{DATA_DIR}/{x}", data_transforms[x])
    for x in ["train", "val"]
}

dataloaders = {
    x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x == "train"))
    for x in ["train", "val"]
}

print(f"Class Mapping: {image_datasets["train"].class_to_idx}")

# model setup
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 1)   # Single output neuron for binary classification
model = model.to(DEVICE)


# Loss function and Optimizer
criterion = nn.BCEWithLogitsLoss()      # Combined Sigmoid + Binary Cross Entropy
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\nEpoch: {epoch + 1}/{EPOCHS}")
    for phase in ["train", "val"]:
        model.train() if phase == "train" else model.eval()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)

            optimizer.zero_grad()
            with torch.set_grad_enabled(phase == "train"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                preds = (torch.sigmoid(outputs) > 0.5).float()

                if phase == "train":
                    loss.backward()
                    optimizer.step()
        
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(image_datasets[phase])
        epoch_acc = running_corrects.double() / len(image_datasets[phase])
        print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

        if phase == "val" and epoch_acc > best_acc:
            best_acc = epoch_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, "best_model.pth")

print(f"\nTraining Complete. Best Val Acc: {best_acc:.4f}")
