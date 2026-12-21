import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

MODEL_PATH = "best_student_model.keras"
FRUIT_CLASSES = [
    "Apple",
    "Banana",
    "Cherry",
    "Coconut",
    "Dragonfruit",
    "Fig",
    "Grape",
]

st.set_page_config(page_title="Fruit Detector", page_icon="🍎")
st.title("🍎 Fruit Detection & Classification")
st.write("Upload a fruit image to detect and classify it.")


@st.cache_resource
def load_model(path: str):
    return tf.keras.models.load_model(path)


try:
    model = load_model(MODEL_PATH)
    expected_shape = getattr(model, "input_shape", (None, 224, 224, 3))
    if isinstance(expected_shape, list):
        expected_shape = expected_shape[0]
    target_size = (
        (int(expected_shape[1]), int(expected_shape[2]))
        if expected_shape
        and len(expected_shape) >= 3
        and expected_shape[1]
        and expected_shape[2]
        else (224, 224)
    )
except Exception as exc:
    st.error(f"Error loading model from '{MODEL_PATH}': {exc}")
    st.stop()


def preprocess_image(image: Image.Image) -> np.ndarray:
    rgb_image = image.convert("RGB").resize(target_size)
    arr = np.asarray(rgb_image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


uploaded_file = st.file_uploader(
    "Choose a fruit image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Fruit Image", use_container_width=True)

    with st.spinner("Detecting fruit..."):
        try:
            processed_img = preprocess_image(image)
            prediction = model.predict(processed_img, verbose=0)[0]

            predicted_idx = int(np.argmax(prediction))
            confidence = float(prediction[predicted_idx] * 100.0)
            predicted_fruit = (
                FRUIT_CLASSES[predicted_idx]
                if predicted_idx < len(FRUIT_CLASSES)
                else "Unknown"
            )

            st.subheader("Best Prediction")
            st.success(f"**{predicted_fruit}** ({confidence:.2f}% confidence)")

            st.subheader("Top Matches")
            top_count = min(len(FRUIT_CLASSES), len(prediction))
            chart_data = {
                FRUIT_CLASSES[i]: float(prediction[i] * 100.0)
                for i in range(top_count)
            }
            st.bar_chart(chart_data)
        except Exception as e:
            st.error(f"Prediction error: {e}")
