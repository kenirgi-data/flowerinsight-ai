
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



st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

:root {
  --forest: #173f35;
  --leaf: #2d765d;
  --mint: #dff2e7;
  --cream: #f7f8f2;
  --ink: #20332c;
}
.stApp {
  background:
    radial-gradient(ellipse at 8% 3%, rgba(172, 211, 180, .28), transparent 30%),
    radial-gradient(ellipse at 92% 18%, rgba(235, 210, 155, .20), transparent 28%),
    linear-gradient(180deg, #f8faf5 0%, #f1f6ef 55%, #f8f8f2 100%);
  color: var(--ink);
  font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: rgba(248,250,245,.72); }
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
h1, h2, h3, p, label, [data-testid="stMetricValue"] { font-family: 'DM Sans', sans-serif; }
h1 { color: var(--forest); letter-spacing: -1.8px; }
h2, h3 { color: #244b3d; letter-spacing: -.5px; }
.hero {
  position: relative; overflow: hidden; padding: 2.8rem 3rem;
  border-radius: 28px; color: #f7fff8;
  background: linear-gradient(118deg, #12382f 0%, #1d5a45 58%, #34765a 100%);
  box-shadow: 0 22px 55px rgba(24,70,53,.18);
  animation: riseIn .8s ease both;
}
.hero:before, .hero:after {
  content: ''; position: absolute; border-radius: 50%; pointer-events: none;
  border: 1px solid rgba(255,255,255,.16);
}
.hero:before { width: 330px; height: 330px; right: -85px; top: -170px; box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025); }
.hero:after { width: 190px; height: 190px; right: 115px; bottom: -145px; background: rgba(218,239,207,.08); }
.hero-kicker { color: #c5e7cf; font-size: .78rem; font-weight: 800; letter-spacing: 2.5px; text-transform: uppercase; }
.hero-title { color: white; font-family: 'Playfair Display', Georgia, serif; font-size: clamp(2.2rem,5vw,3.6rem); font-weight: 700; line-height: 1.08; margin: .65rem 0 .8rem; }
.hero-copy { color: rgba(246,255,247,.82); font-size: 1.02rem; max-width: 700px; line-height: 1.7; }
.hero-pill { display: inline-block; margin-top: 1.25rem; padding: .48rem .85rem; border: 1px solid rgba(255,255,255,.25); border-radius: 999px; color: #e8f6e9; background: rgba(255,255,255,.09); font-size: .78rem; }
.section-heading { margin: 2.2rem 0 .8rem; color: #234b3c; font-weight: 800; font-size: 1.35rem; }
div[data-testid="stMetric"] {
  background: rgba(255,255,255,.78); border: 1px solid rgba(55,105,78,.12);
  border-radius: 18px; padding: 1rem 1.2rem; box-shadow: 0 8px 24px rgba(31,70,49,.06);
  transition: transform .25s ease, box-shadow .25s ease;
}
div[data-testid="stMetric"]:hover { transform: translateY(-4px); box-shadow: 0 14px 30px rgba(31,70,49,.11); }
div[data-testid="stMetricLabel"] { color: #648071; font-weight: 700; }
div[data-testid="stMetricValue"] { color: var(--forest); font-weight: 800; }
[data-testid="stFileUploader"] {
  background: rgba(255,255,255,.72); border: 1.5px dashed #8eb59a;
  border-radius: 20px; padding: 1rem; transition: border-color .25s, background .25s, transform .25s;
}
[data-testid="stFileUploader"]:hover { border-color: #34765a; background: #f4fbf4; transform: translateY(-2px); }
.stButton > button {
  border: 0; border-radius: 14px; padding: .72rem 1.2rem;
  background: linear-gradient(105deg, #1c5a43, #39825e); color: white;
  font-weight: 800; letter-spacing: .2px; box-shadow: 0 8px 18px rgba(31,91,63,.20);
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}
.stButton > button:hover { transform: translateY(-3px) scale(1.01); box-shadow: 0 13px 25px rgba(31,91,63,.28); filter: brightness(1.06); color: white; }
.stButton > button:active { transform: translateY(1px) scale(.985); }
div[data-testid="stProgress"] > div > div { background: linear-gradient(90deg,#2d765d,#8ebf82); border-radius: 99px; }
div[data-testid="stProgress"] > div { background: #e4eee4; border-radius: 99px; }
div[data-testid="stAlert"] { border-radius: 14px; }
hr { border-color: rgba(47,91,65,.13); margin: 1.8rem 0; }
[data-testid="stImage"] img { border-radius: 18px; box-shadow: 0 12px 32px rgba(27,59,42,.13); }
.result-card {
  background: rgba(255,255,255,.82); border: 1px solid rgba(49,101,71,.13);
  border-radius: 20px; padding: 1.1rem 1.3rem; margin: .45rem 0 1rem;
  box-shadow: 0 8px 24px rgba(30,70,48,.055); animation: riseIn .55s ease both;
}
.result-card h3 { margin-top: 0; color: #1e563f; }
.footer-note { text-align:center; color:#718679; font-size:.82rem; padding:1.4rem 0 .2rem; }
@keyframes riseIn { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }
@media (max-width: 700px) {
  [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 2rem; }
  .hero { padding: 2rem 1.4rem; border-radius: 22px; }
  .hero-copy { font-size: .94rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
}
</style>
""", unsafe_allow_html=True)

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

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Botanical intelligence · Deep learning</div>
  <div class="hero-title">FlowerInsight AI</div>
  <div class="hero-copy">
    Kenali keindahan 102 kategori bunga dengan kecerdasan buatan.
    Bandingkan prediksi ResNet50 dan MobileNetV2, lalu jelajahi
    area perhatian model melalui visualisasi Grad-CAM.
  </div>
  <div class="hero-pill">✿ Oxford Flowers 102 &nbsp;·&nbsp; 2 AI Models &nbsp;·&nbsp; Explainable AI</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-heading">✦ Ringkasan sistem</div>', unsafe_allow_html=True)

models = load_models()

col1, col2 = st.columns(2)

with col1:
    st.metric("Jumlah Kategori", "102")

with col2:
    st.metric("Model Deep Learning", "2")

st.markdown('<div class="section-heading">✦ Mulai analisis bunga</div>', unsafe_allow_html=True)
st.caption("Unggah foto bunga yang jelas untuk mendapatkan hasil klasifikasi dari kedua model.")

uploaded_file = st.file_uploader(
    "Pilih gambar bunga",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown('<div class="section-heading">✦ Pratinjau gambar</div>', unsafe_allow_html=True)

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
                st.markdown('<div class="section-heading">✦ Hasil prediksi AI</div>', unsafe_allow_html=True)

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
                st.markdown('<div class="section-heading">✦ Explainable AI · Grad-CAM</div>', unsafe_allow_html=True)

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

st.markdown('<div class="footer-note">FLOWERINSIGHT AI &nbsp;·&nbsp; Oxford Flowers 102 &nbsp;·&nbsp; ResNet50 &nbsp;·&nbsp; MobileNetV2 &nbsp;·&nbsp; Grad-CAM<br>Made for learning and exploration</div>', unsafe_allow_html=True)
