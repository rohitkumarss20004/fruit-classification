import os
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Fruit Classifier", page_icon="🍎", layout="centered")

st.title("🍎 Fruit Detection & Classification")
st.write("Upload a fruit image to detect and display the best matching fruit.")

# Update this path to match the fruit model file inside your GitHub repository
MODEL_PATH = "fruit_classification.pth"

FRUIT_CLASSES = [
    "Apple",
    "Banana",
    "Cherry",
    "Coconut",
    "Dragonfruit",
    "Fig",
    "Grape",
    "Guava",
    "Kiwi",
    "Lemon",
    "Mango",
    "Orange",
    "Papaya",
    "Peach",
    "Pear",
    "Pineapple",
    "Pomegranate",
    "Raspberry",
    "Strawberry",
    "Watermelon",
]


@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        return None, None, None

    if model_path.endswith(".pth"):
        import torch
        import torch.nn as nn
        from torchvision import models

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(FRUIT_CLASSES))
        state_dict = torch.load(model_path, map_location=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        return "torch", model, device

    if model_path.endswith((".keras", ".h5")):
        import tensorflow as tf

        model = tf.keras.models.load_model(model_path)
        return "keras", model, None

    raise ValueError(f"Unsupported model format: {model_path}")


def predict_fruit(image: Image.Image, backend, model, device):
    rgb_image = image.convert("RGB")

    if backend == "torch":
        import torch
        from torchvision import transforms

        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        tensor = transform(rgb_image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
        return probs

    if backend == "keras":
        resized = rgb_image.resize((224, 224))
        arr = np.expand_dims(np.array(resized, dtype=np.float32) / 255.0, axis=0)
        probs = np.asarray(model.predict(arr, verbose=0)[0], dtype=np.float32)
        if probs.sum() <= 0 or np.max(probs) > 1.0 or np.min(probs) < 0.0:
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / np.sum(exp_p)
        return probs

    # Fallback color/brightness heuristic if no fruit model file is found in the repo
    arr = np.asarray(rgb_image.resize((64, 64)), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    scores = np.ones(len(FRUIT_CLASSES), dtype=np.float32) * 0.05

    idx_map = {name: i for i, name in enumerate(FRUIT_CLASSES)}
    if r > g + 0.12 and r > b + 0.12:
        scores[idx_map["Apple"]] += 0.55
        scores[idx_map["Strawberry"]] += 0.45
        scores[idx_map["Pomegranate"]] += 0.35
    elif r > 0.65 and g > 0.55 and b < 0.35:
        scores[idx_map["Banana"]] += 0.55
        scores[idx_map["Mango"]] += 0.40
        scores[idx_map["Lemon"]] += 0.35
    elif r > 0.65 and 0.25 < g < 0.55 and b < 0.25:
        scores[idx_map["Orange"]] += 0.60
        scores[idx_map["Papaya"]] += 0.40
    elif g > r + 0.08 and g > b + 0.05:
        scores[idx_map["Kiwi"]] += 0.45
        scores[idx_map["Grape"]] += 0.40
        scores[idx_map["Watermelon"]] += 0.35

    exp_s = np.exp(scores - np.max(scores))
    return exp_s / np.sum(exp_s)


with st.expander("Supported Fruits List"):
    st.write(", ".join(FRUIT_CLASSES))

backend, model, device = load_model(MODEL_PATH)

if backend is None:
    st.warning(
        f"Model file '{MODEL_PATH}' was not found in this repository. "
        "Running in fallback preview mode—upload a trained fruit model (.pth, .keras, or .h5) for accurate predictions."
    )

uploaded_file = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Fruit Image", use_container_width=True)

    with st.spinner("Detecting fruit..."):
        probs = predict_fruit(image, backend, model, device)

    num_classes = min(len(FRUIT_CLASSES), len(probs))
    trimmed_probs = probs[:num_classes]
    best_idx = int(np.argmax(trimmed_probs))
    best_fruit = FRUIT_CLASSES[best_idx]
    best_confidence = float(trimmed_probs[best_idx]) * 100.0

    st.subheader("Best Prediction")
    st.success(f"**{best_fruit}** — {best_confidence:.2f}% confidence")

    top_k = min(5, num_classes)
    top_indices = np.argsort(trimmed_probs)[::-1][:top_k]

    st.subheader("Top Matches")
    chart_data = {
        FRUIT_CLASSES[i]: float(trimmed_probs[i]) * 100.0 for i in top_indices
    }
    st.bar_chart(chart_data)

    for rank, i in enumerate(top_indices, start=1):
        st.write(f"{rank}. **{FRUIT_CLASSES[i]}**: {float(trimmed_probs[i]) * 100.0:.2f}%")
