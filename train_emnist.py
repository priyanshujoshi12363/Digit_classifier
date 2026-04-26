import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import EMNIST
from torch.utils.data import DataLoader
from model import CNN
import os
import torchvision.transforms.functional as TF

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

def fix_emnist(img):
    img = TF.rotate(img, -90)
    img = TF.hflip(img)
    return img

train_transform = transforms.Compose([
    transforms.Lambda(fix_emnist),
    transforms.RandomRotation(20),
    transforms.RandomAffine(0, translate=(0.2, 0.2), scale=(0.8, 1.2)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

test_transform = transforms.Compose([
    transforms.Lambda(fix_emnist),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_data = EMNIST(root="data", split="digits", train=True, download=True, transform=train_transform)
test_data = EMNIST(root="data", split="digits", train=False, download=True, transform=test_transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

model = CNN().to(device)

if os.path.exists("cnn_mnist.pth"):
    model.load_state_dict(torch.load("cnn_mnist.pth", map_location=device))
    print("Loaded existing model")
else:
    print("Training fresh model ")

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 8

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Accuracy: {acc:.2f}%")

torch.save(model.state_dict(), "cnn_mnist.pth")
print("Model updated and saved ")