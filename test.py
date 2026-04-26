import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from model import CNN

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN().to(device)
model.load_state_dict(torch.load("cnn_mnist.pth", map_location=device))
model.eval()

print("Model loaded")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

while True:
    img_path = input("Enter image path : ")

    if img_path.lower() == "exit":
        break

    try:
        img = Image.open(img_path).convert("L")
        img = ImageOps.invert(img)
        img = img.resize((28, 28))

        img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img)

            probs = F.softmax(output, dim=1)

            confidence, pred = torch.max(probs, 1)

        print(f"\nPrediction: {pred.item()}")
        print(f"Confidence: {confidence.item() * 100:.2f}%")

        top3_prob, top3_idx = torch.topk(probs, 3)

        print("\nTop 3 Predictions:")
        for i in range(3):
            print(f"{top3_idx[0][i].item()} → {top3_prob[0][i].item() * 100:.2f}%")

        print("-" * 30)

    except Exception as e:
        print("Error:", e)