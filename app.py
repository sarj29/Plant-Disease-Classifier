import json
import torch
import streamlit as st
from PIL import Image
from torchvision import transforms

from model import PlantDiseaseCNN

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(
    page_title="Plant Disease Classifier",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Disease Classifier")
st.write("Upload a plant leaf image to identify the disease.")

# ------------------------------
# Device
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------
# Load Class Names
# ------------------------------
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# ------------------------------
# Create Model
# ------------------------------
model = PlantDiseaseCNN(num_classes=len(class_names))

model.load_state_dict(
    torch.load("best_model.pth", map_location=device)
)

model.to(device)
model.eval()

# ------------------------------
# Image Transform
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------------
# Upload Image
# ------------------------------
uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

# ------------------------------
# Prediction
# ------------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probabilities, 1)

    predicted_class = class_names[prediction.item()]

    st.success(f"Prediction: {predicted_class}")

    st.write(f"Confidence: {confidence.item()*100:.2f}%")