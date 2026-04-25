import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, models
from PIL import Image

BASE_DIR = r"C:\Users\Knightingale\Desktop\PCB DETECT\AI_Version"
BOARDS_DIR = os.path.join(BASE_DIR, "boards")
BOARD_NAME = "Board2"
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
IMAGE_SIZE = 128
TRAIN_SPLIT = 0.8

class ComponentDataset(Dataset):
    def __init__(self, component_dir, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        present_dir = os.path.join(component_dir, "present")
        if os.path.exists(present_dir):
            for f in os.listdir(present_dir):
                if f.endswith('.jpg'):
                    self.images.append(os.path.join(present_dir, f))
                    self.labels.append(1)
        missing_dir = os.path.join(component_dir, "missing")
        if os.path.exists(missing_dir):
            for f in os.listdir(missing_dir):
                if f.endswith('.jpg'):
                    self.images.append(os.path.join(missing_dir, f))
                    self.labels.append(0)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

def create_model():
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    num_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_features, 2)
    return model

def train_model(model, train_loader, val_loader, device, epochs=EPOCHS):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    best_acc = 0.0
    best_model_state = None
    for epoch in range(epochs):
        model.train()
        running_corrects = 0
        total = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_corrects += torch.sum(preds == labels.data)
            total += inputs.size(0)
        scheduler.step()
        model.eval()
        val_corrects = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)
                val_total += inputs.size(0)
        val_acc = val_corrects.double() / val_total
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = model.state_dict().copy()
    if best_model_state:
        model.load_state_dict(best_model_state)
    return model, best_acc

def main():
    board_path = os.path.join(BOARDS_DIR, BOARD_NAME)
    dataset_dir = os.path.join(board_path, "dataset")
    model_dir = os.path.join(board_path, "model")
    rois_dir = os.path.join(board_path, "rois")
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rois_path = os.path.join(rois_dir, "component_rois.json")
    if not os.path.exists(rois_path):
        print("ERROR: ROIs not found")
        return
    with open(rois_path, 'r') as f:
        rois = json.load(f)
    component_names = [roi['name'] for roi in rois]
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    for name in component_names:
        comp_dir = os.path.join(dataset_dir, name)
        if not os.path.exists(comp_dir):
            print(f"WARNING: Dataset folder not found for {name}, skipping")
            continue
        dataset = ComponentDataset(comp_dir, transform=train_transform)
        if len(dataset) < 10:
            print(f"WARNING: Not enough images for {name} ({len(dataset)}), skipping")
            continue
        train_size = int(TRAIN_SPLIT * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        model = create_model()
        model = model.to(device)
        model, best_acc = train_model(model, train_loader, val_loader, device)
        model_path = os.path.join(model_dir, f"{name}_model.pth")
        torch.save({
            'model_state_dict': model.state_dict(),
            'component_name': name,
            'accuracy': best_acc.item(),
            'image_size': IMAGE_SIZE,
        }, model_path)

if __name__ == "__main__":
    main()
