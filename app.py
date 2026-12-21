from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Klasifikasi Kematangan Pisang", page_icon="🍌")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATHS = {
    "MobileNetV2": BASE_DIR / "mobilenetv2_pisang.keras",
    "EfficientNetV2B0": BASE_DIR / "efficientnetv2b0_pisang.keras",
}
COMPARE_OPTION = "Bandingkan kedua model"
CLASS_NAMES = ["overripe", "ripe", "rotten", "unripe"]
LABEL_ID = {
    "overripe": "Terlalu matang",
    "ripe": "Matang",
    "rotten": "Busuk",
    "unripe": "Belum matang",
}
IMG_SIZE = (224, 224)


@st.cache_resource
def load_model(model_name):
    return tf.keras.models.load_model(MODEL_PATHS[model_name], compile=False)


def prepare_image(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    # Kedua model sudah memiliki preprocessing sendiri dari notebook.
    return np.expand_dims(np.array(image, dtype="float32"), axis=0)


def show_prediction(model_name, batch):
    st.subheader(model_name)
    if not MODEL_PATHS[model_name].is_file():
        st.error(f"File model tidak ditemukan: {MODEL_PATHS[model_name].name}")
        return

    with st.spinner(f"{model_name} sedang memprediksi..."):
        probs = load_model(model_name).predict(batch, verbose=0)[0]

    top = int(np.argmax(probs))
    st.write(f"Hasil: **{LABEL_ID[CLASS_NAMES[top]]}** ({CLASS_NAMES[top]})")
    st.write(f"Keyakinan model: {probs[top] * 100:.1f}%")
    st.write("Peluang tiap kelas")
    for name, probability in zip(CLASS_NAMES, probs):
        st.progress(
            float(probability),
            text=f"{LABEL_ID[name]} ({name}): {probability * 100:.1f}%",
        )


st.title("Klasifikasi Kematangan Pisang")
st.write(
    "Unggah foto pisang untuk memprediksi tingkat kematangannya dengan "
    "MobileNetV2 atau EfficientNetV2B0."
)

selection = st.radio("Pilih model", [*MODEL_PATHS, COMPARE_OPTION])
file = st.file_uploader("Pilih foto pisang", type=["jpg", "jpeg", "png"])

if file is not None:
    img = Image.open(file)
    st.image(img, caption="Foto yang diunggah", use_container_width=True)
    batch = prepare_image(img)

    if selection == COMPARE_OPTION:
        columns = st.columns(2)
        for column, model_name in zip(columns, MODEL_PATHS):
            with column:
                show_prediction(model_name, batch)
    else:
        show_prediction(selection, batch)
