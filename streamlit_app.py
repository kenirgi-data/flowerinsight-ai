
from pathlib import Path
from io import BytesIO

import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from huggingface_hub import hf_hub_download


# =====================================================
# KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="FlowerInsight AI",
    page_icon="🌸",
    layout="wide"
)

HF_MODEL_REPO = "Kenirgi/flowerinsight-models"
IMG_SIZE = (224, 224)


# =====================================================
# MEMUAT MODEL DARI HUGGING FACE
# =====================================================

@st.cache_resource
def load_models():

    models = {}

    for filename, model_name in [
        ("resnet50.keras", "ResNet50"),
        ("mobilenetv2.keras", "MobileNetV2")
    ]:
        try:
            model_path = hf_hub_download(
                repo_id=HF_MODEL_REPO,
                filename=filename,
                repo_type="model"
            )

            models[model_name] = tf.keras.models.load_model(
                model_path,
                compile=False
            )

        except Exception as e:
            st.error(f"Gagal memuat {model_name}: {e}")
            models[model_name] = None

    return models


# =====================================================
# PREPROCESSING GAMBAR
# =====================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB").resize(IMG_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if model_name == "ResNet50":
        image_array = (
            tf.keras.applications.resnet50.preprocess_input(
                image_array.copy()
            )
        )

    else:
        image_array = (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array.copy()
            )
        )

    return np.expand_dims(image_array, axis=0)


# =====================================================
# PREDIKSI
# =====================================================

def predict_image(image, model, model_name):

    input_array = preprocess_image(
        image,
        model_name
    )

    probabilities = model.predict(
        input_array,
        verbose=0
    )[0]

    top_indices = np.argsort(
        probabilities
    )[-3:][::-1]

    results = []

    for index in top_indices:

        results.append({
            "category": int(index) + 1,
            "confidence": float(probabilities[index] * 100)
        })

    return results


# =====================================================
# GRAD-CAM RESNET50
# =====================================================

def generate_gradcam(image, model):

    base = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    conv_layer = next(
        layer for layer in reversed(base.layers)
        if isinstance(layer, tf.keras.layers.Conv2D)
    )

    feature_model = tf.keras.Model(
        inputs=base.input,
        outputs=[conv_layer.output, base.output]
    )

    img = image.convert("RGB").resize(IMG_SIZE)

    original = np.asarray(
        img,
        dtype=np.float32
    )

    x = tf.keras.applications.resnet50.preprocess_input(
        original.copy()
    )

    x = tf.convert_to_tensor(x[None, ...])

    with tf.GradientTape() as tape:

        conv_output, base_output = feature_model(
            x,
            training=False
        )

        predictions = base_output

        base_index = model.layers.index(base)

        for layer in model.layers[base_index + 1:]:
            predictions = layer(
                predictions,
                training=False
            )

        class_id = tf.argmax(predictions[0])
        class_score = predictions[:, class_id]

    gradients = tape.gradient(
        class_score,
        conv_output
    )

    if gradients is None:
        raise RuntimeError("Gradien Grad-CAM tidak ditemukan.")

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    cam = tf.reduce_sum(
        conv_output[0] * weights,
        axis=-1
    )

    cam = tf.maximum(cam, 0)

    cam = cam / (
        tf.reduce_max(cam) + 1e-8
    )

    cam = tf.image.resize(
        cam[..., tf.newaxis],
        IMG_SIZE
    ).numpy().squeeze()

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.imshow(original.astype(np.uint8))
    ax.imshow(cam, cmap="jet", alpha=0.4)
    ax.set_title(
        f"Grad-CAM - Kategori {int(class_id.numpy()) + 1}"
    )
    ax.axis("off")

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)
    buffer.seek(0)

    return buffer


# =====================================================
# TAMPILAN UTAMA
# =====================================================

st.title("🌸 FlowerInsight AI")
st.subheader(
    "Klasifikasi 102 Kategori Bunga Menggunakan "
    "ResNet50, MobileNetV2, dan Grad-CAM"
)

st.markdown(
    """
    Unggah gambar bunga untuk mendapatkan prediksi
    dari dua model Deep Learning dan melihat visualisasi
    Explainable AI menggunakan Grad-CAM.
    """
)

st.divider()

models = load_models()

col1, col2 = st.columns(2)

with col1:
    st.metric("Jumlah Kategori", "102")

with col2:
    st.metric("Model Deep Learning", "2")

st.divider()

uploaded_file = st.file_uploader(
    "Pilih gambar bunga",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Gambar yang Diunggah")

        st.image(
            image,
            caption="Gambar input",
            width=350
        )

        if st.button(
            "🔍 Analisis Gambar",
            type="primary",
            use_container_width=True
        ):

            available_models = {
                name: model
                for name, model in models.items()
                if model is not None
            }

            if not available_models:
                st.error("Tidak ada model yang berhasil dimuat.")

            else:

                results = {}

                with st.spinner("Sedang menganalisis gambar..."):

                    for model_name, model in available_models.items():

                        results[model_name] = predict_image(
                            image,
                            model,
                            model_name
                        )

                st.success("Analisis gambar selesai!")

                st.divider()
                st.header("Hasil Prediksi")

                columns = st.columns(len(results))

                for column, (model_name, predictions) in zip(
                    columns,
                    results.items()
                ):

                    with column:

                        st.subheader(model_name)

                        for i, prediction in enumerate(predictions):

                            st.markdown(
                                f"**Top {i + 1}: Kategori "
                                f"{prediction['category']}**"
                            )

                            st.progress(
                                min(
                                    prediction["confidence"] / 100,
                                    1.0
                                )
                            )

                            st.write(
                                f"Confidence: "
                                f"{prediction['confidence']:.2f}%"
                            )

                st.divider()
                st.header("Explainable AI - Grad-CAM")

                resnet_model = models.get("ResNet50")

                if resnet_model is not None:

                    try:

                        with st.spinner("Membuat visualisasi Grad-CAM..."):

                            gradcam_image = generate_gradcam(
                                image,
                                resnet_model
                            )

                        st.image(
                            gradcam_image,
                            caption="Visualisasi Grad-CAM ResNet50",
                            width=500
                        )

                    except Exception as e:
                        st.warning(
                            f"Grad-CAM gagal dibuat: {e}"
                        )

                else:
                    st.info(
                        "Grad-CAM membutuhkan model ResNet50."
                    )

    except Exception as e:
        st.error(f"Gambar gagal diproses: {e}")


st.divider()

st.caption(
    "FlowerInsight AI | Oxford Flowers 102 | "
    "ResNet50 • MobileNetV2 • Grad-CAM"
)
