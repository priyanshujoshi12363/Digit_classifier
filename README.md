# 🧠 Handwritten Digit Classifier (CNN + EMNIST)

A powerful **Handwritten Digit Recognition System** built using **Convolutional Neural Networks (CNNs)** with PyTorch.
This project is designed to move beyond basic MNIST classification and handle **real-world handwritten digits** with improved generalization.

---

## 🚀 Project Overview

This model classifies handwritten digits (0–9) from images using deep learning.

It is trained using:

* **MNIST dataset** (for foundational learning)
* **EMNIST dataset** (for real-world handwriting variation)

---

## 🧠 How It Works

### 🔹 1. Image Input

* Accepts an image file (custom or dataset)
* Converts it to grayscale
* Resizes it to 28×28 pixels

---

### 🔹 2. Data Preprocessing

* Normalizes pixel values
* Applies transformations for consistency
* Ensures compatibility with training data distribution

---

### 🔹 3. CNN Feature Extraction

The Convolutional Neural Network extracts patterns from the image:

```
Input Image → Convolution → ReLU → Pooling → Feature Maps
```

The model learns:

* Edges
* Curves
* Shapes
* Digit structures

---

### 🔹 4. Classification (MLP Layer)

After feature extraction:

```
Feature Maps → Flatten → Fully Connected Layers → Output
```

The network predicts probabilities for each digit (0–9).

---

### 🔹 5. Prediction Output

The model returns:

* Predicted digit
* Confidence score
* Top-3 predictions

Example:

```
Prediction: 9
Confidence: 91.23%

Top Predictions:
9 → 91.23%
4 → 5.10%
7 → 2.45%
```

---

## 📂 Project Structure

```
Handwritten_Digit_Classifier/
│
├── main/
│   ├── model.py          # CNN architecture
│   ├── train.py          # MNIST training
│   ├── train_emnist.py   # EMNIST training (real-world)
│   ├── continue.py       # Continue training existing model
│   ├── test.py           # Test on custom images
│   
│
├── data/                 # Dataset storage
├── cnn_mnist.pth         # Saved model weights
└── README.md
```

---

## ⚙️ Technologies Used

* Python 🐍
* PyTorch 🔥
* Torchvision
* NumPy
* PIL (Image Processing)

---

## 🏋️ Training Strategy

### Phase 1: MNIST Training

* Learns basic digit structure
* Achieves high baseline accuracy

### Phase 2: EMNIST Training

* Introduces handwriting variations
* Improves generalization

### Phase 3: Fine-Tuning

* Model continues learning from saved weights
* Adapts to new data progressively

---

## 🔄 Workflow

```
Image → Preprocessing → CNN → Feature Extraction → MLP → Prediction
```

---

## 🧪 Usage

### Train Model

```
python main/train.py
```

### Train with EMNIST

```
python main/train_emnist.py
```

### Test Model

```
python main/test.py
```

---

## 📊 Model Capabilities

* Recognizes digits from images
* Handles varied handwriting styles
* Provides confidence-based predictions
* Supports continuous training (model updating)

---

## 🔥 Key Highlights

* CNN-based architecture for spatial understanding
* Combination of MNIST and EMNIST datasets
* Real-world image testing support
* Confidence scoring for predictions
* Modular and scalable project structure

---

## 🎯 Future Scope

* Integration with custom handwritten datasets
* Real-time digit recognition (camera input)
* Web or mobile deployment
* Advanced architectures (ResNet, MobileNet)

---

## 🧑‍💻 Author

Built as part of deep learning exploration and real-world AI system development 🚀

---

## ⭐ Support

If you found this useful, consider giving this project a ⭐ and sharing it!
