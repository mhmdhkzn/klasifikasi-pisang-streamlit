import csv
import io
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Kematangan Pisang",
    page_icon="🍌",
    layout="wide",
)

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
    # Kedua model sudah memiliki preprocessing dari notebook training.
    return np.expand_dims(np.array(image, dtype="float32"), axis=0)


def predict(model_name, image_batch):
    if not MODEL_PATHS[model_name].is_file():
        raise FileNotFoundError(f"File model {MODEL_PATHS[model_name].name} tidak ditemukan.")

    with st.spinner(f"{model_name} sedang menganalisis foto..."):
        return load_model(model_name).predict(image_batch, verbose=0)[0]


def show_prediction(model_name, probabilities):
    best_index = int(np.argmax(probabilities))
    best_class = CLASS_NAMES[best_index]

    with st.container(border=True):
        st.markdown(f"### {model_name}")
        st.markdown(f"## 🍌 {LABEL_ID[best_class]}")
        st.metric("Keyakinan model", f"{probabilities[best_index] * 100:.1f}%")
        st.markdown("**Peluang setiap kelas**")

        ranked_indices = np.argsort(probabilities)[::-1]
        for index in ranked_indices:
            class_name = CLASS_NAMES[index]
            probability = float(probabilities[index])
            st.progress(
                probability,
                text=f"{LABEL_ID[class_name]} · {probability * 100:.1f}%",
            )


def make_csv(predictions):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Model", "Urutan", "Kelas", "Peluang (%)"])

    for model_name, probabilities in predictions.items():
        ranked_indices = np.argsort(probabilities)[::-1]
        for rank, index in enumerate(ranked_indices, start=1):
            class_name = CLASS_NAMES[index]
            writer.writerow(
                [model_name, rank, LABEL_ID[class_name], f"{probabilities[index] * 100:.2f}"]
            )

    return output.getvalue().encode("utf-8-sig")


with st.sidebar:
    st.title("🍌 PisangCheck")
    st.caption("Klasifikasi kematangan dengan transfer learning")
    st.divider()
    selection = st.radio(
        "Pilih mode prediksi",
        [*MODEL_PATHS, COMPARE_OPTION],
        help="Mode perbandingan menjalankan kedua model pada foto yang sama.",
    )
    st.divider()
    st.markdown("**Kategori kematangan**")
    st.markdown("🍃 Belum matang")
    st.markdown("🍌 Matang")
    st.markdown("🟤 Terlalu matang")
    st.markdown("⚫ Busuk")


st.title("Klasifikasi Kematangan Pisang")
st.write(
    "Unggah foto pisang untuk melihat prediksi MobileNetV2 atau EfficientNetV2B0. "
    "Pilih mode perbandingan untuk melihat hasil kedua model berdampingan."
)
st.caption("Pilih mode di panel kiri, lalu unggah foto pisang yang ingin dianalisis.")

uploaded_file = st.file_uploader(
    "Unggah foto pisang",
    type=["jpg", "jpeg", "png"],
    help="Gunakan foto yang terang dan menampilkan pisang dengan jelas.",
)

if uploaded_file is None:
    with st.container(border=True):
        st.markdown("### 📸 Mulai dengan sebuah foto")
        st.write(
            "Pilih gambar JPG atau PNG untuk melihat hasil klasifikasi dan peluang "
            "empat kategori kematangan."
        )
else:
    image = Image.open(uploaded_file).convert("RGB")
    image_batch = prepare_image(image)
    preview_column, results_column = st.columns([0.85, 1.5], gap="large")

    with preview_column:
        st.subheader("Foto yang dianalisis")
        st.image(image, use_container_width=True)
        st.caption("Hasil dapat berubah sesuai pencahayaan dan sudut foto.")

    with results_column:
        st.subheader("Hasil prediksi")
        model_names = list(MODEL_PATHS) if selection == COMPARE_OPTION else [selection]
        predictions = {name: predict(name, image_batch) for name in model_names}

        if len(predictions) == 2:
            first_result, second_result = st.columns(2, gap="medium")
            with first_result:
                show_prediction("MobileNetV2", predictions["MobileNetV2"])
            with second_result:
                show_prediction("EfficientNetV2B0", predictions["EfficientNetV2B0"])
        else:
            model_name, probabilities = next(iter(predictions.items()))
            show_prediction(model_name, probabilities)

        st.download_button(
            "⬇️ Unduh ringkasan prediksi (.csv)",
            data=make_csv(predictions),
            file_name="hasil_klasifikasi_pisang.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.divider()
st.caption(
    "Praktikum Deep Learning · MobileNetV2 dan EfficientNetV2B0 · "
    "Skor menunjukkan keyakinan model, bukan jaminan prediksi selalu benar."
)
