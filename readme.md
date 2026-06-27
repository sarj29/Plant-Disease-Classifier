# 🌿 Plant Disease Classification using CNN (PyTorch)

A deep learning web application that classifies plant leaf diseases from images using a custom Convolutional Neural Network (CNN) built from scratch in PyTorch and deployed with Streamlit.

---

![working sample](sample-1.png)

## Features

- 🌱 Classifies 15 plant disease classes
- 🧠 Custom CNN built from scratch (No transfer learning)
- 📤 Upload a leaf image for prediction
- 📊 Displays predicted disease with confidence score
- 🚀 Interactive Streamlit web application

---

## Dataset

- **Dataset:** PlantVillage
- **Classes:** 15
- **Images:** 20,639

Example classes:

- Pepper Bell Healthy
- Pepper Bell Bacterial Spot
- Potato Early Blight
- Potato Late Blight
- Potato Healthy
- Tomato Early Blight
- Tomato Late Blight
- Tomato Leaf Mold
- Tomato Mosaic Virus
- Tomato Yellow Leaf Curl Virus
- Tomato Healthy

---

## Tech Stack

- Python
- PyTorch
- Torchvision
- Streamlit
- Pillow
- NumPy

---

## Model Architecture

The model is a custom CNN consisting of:

- 4 Convolution Blocks
    - Conv2D
    - Batch Normalization
    - ReLU
    - Max Pooling (2×2)
- Adaptive Average Pooling
- Fully Connected Layer
- Dropout
- Softmax Output Layer

---

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```
