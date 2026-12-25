
from pathlib import Path
import sys
import uuid
import traceback
import os

import numpy as np
import tensorflow as tf
from huggingface_hub import hf_hub_download

from flask import Flask, render_template, request, url_for
from PIL import Image, UnidentifiedImageError


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
SRC_DIR = ROOT / "src"

# Model disimpan di Hugging Face agar tidak perlu dimasukkan ke GitHub.
HF_MODEL_REPO = "Kenirgi/flowerinsight-models"

APP_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = APP_DIR / "static" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
MAX_FILE_SIZE = 8 * 1024 * 1024


# =====================================================
# 2. FLASK CONFIGURATION
# =====================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


# =====================================================
# 3. GRAD-CAM IMPORT
# =====================================================

sys.path.insert(0, str(SRC_DIR))

try:
    from gradcam_utils import generate_gradcam

    GRADCAM_AVAILABLE = True

    print("[READY] Grad-CAM utility berhasil dimuat.")

except Exception as exc:

    generate_gradcam = None
    GRADCAM_AVAILABLE = False

    print("[WARNING] Grad-CAM tidak tersedia.")
    print("Detail:", exc)


# =====================================================
# 4. LOAD DEEP LEARNING MODELS
# =====================================================

def load_optional(model_filename, model_name):

    try:

        local_model_path = MODEL_DIR / model_filename

        if local_model_path.exists():
            model_path = local_model_path
            print(f"[INFO] Menggunakan model lokal: {model_path}")
        else:
            print(f"[DOWNLOAD] Mengunduh {model_name} dari Hugging Face...")
            model_path = hf_hub_download(
                repo_id=HF_MODEL_REPO,
                filename=model_filename,
                repo_type="model"
            )

        print(f"[LOADING] Memuat {model_name}...")

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        print(f"[READY] {model_name} berhasil dimuat.")

        return model

    except Exception as exc:

        print(f"[ERROR] Gagal memuat {model_name}: {exc}")

        traceback.print_exc()

        return None


print("\n====================================")
print("       FLOWERINSIGHT AI")
print("====================================")
print("Memuat model Deep Learning...\n")


models = {

    "ResNet50": load_optional(
        "resnet50.keras",
        "ResNet50"
    ),

    "MobileNetV2": load_optional(
        "mobilenetv2.keras",
        "MobileNetV2"
    )

}


print("\n====================================")
print("       MODEL STATUS")
print("====================================")

for name, model in models.items():

    if model is not None:
        print(f"[READY] {name}")
    else:
        print(f"[NOT AVAILABLE] {name}")

print("====================================\n")


# =====================================================
# 5. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")

    image = image.resize(IMG_SIZE)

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

    elif model_name == "MobileNetV2":

        image_array = (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array.copy()
            )
        )

    return image_array


# =====================================================
# 6. MODEL PREDICTION
# =====================================================

def predict_flower(image, model, model_name):

    image_array = preprocess_image(
        image,
        model_name
    )

    input_array = np.expand_dims(
        image_array,
        axis=0
    )

    probabilities = model.predict(
        input_array,
        verbose=0
    )[0]

    top_indices = np.argsort(
        probabilities
    )[-3:][::-1]

    predictions = []

    for index in top_indices:

        predictions.append({

            "category": int(index) + 1,

            "confidence": float(
                probabilities[index] * 100
            )

        })

    return predictions


# =====================================================
# 7. MAIN DASHBOARD ROUTE
# =====================================================

@app.route("/", methods=["GET", "POST"])
def index():

    results = []

    error = None

    gradcam_url = None

    if request.method == "POST":

        uploaded_file = request.files.get("image")

        # ---------------------------------------------
        # CHECK UPLOAD
        # ---------------------------------------------

        if uploaded_file is None or not uploaded_file.filename:

            error = "Silakan pilih gambar terlebih dahulu."

        else:

            try:

                # -------------------------------------
                # READ IMAGE
                # -------------------------------------

                image = Image.open(
                    uploaded_file.stream
                ).convert("RGB")

                print("\n[INFO] Gambar berhasil diterima.")

                # -------------------------------------
                # CHECK MODEL AVAILABILITY
                # -------------------------------------

                if all(
                    model is None
                    for model in models.values()
                ):

                    raise RuntimeError(
                        "Tidak ada model yang berhasil dimuat. "
                        "Periksa folder models."
                    )

                # -------------------------------------
                # PREDICT WITH BOTH MODELS
                # -------------------------------------

                for model_name, model in models.items():

                    if model is None:

                        continue

                    try:

                        print(
                            f"[PREDICTION] Menjalankan {model_name}..."
                        )

                        predictions = predict_flower(
                            image,
                            model,
                            model_name
                        )

                        results.append({

                            "model": model_name,

                            "predictions": predictions

                        })

                        print(
                            f"[SUCCESS] Prediksi {model_name} selesai."
                        )

                    except Exception as exc:

                        print(
                            f"[ERROR] Prediksi {model_name} gagal: {exc}"
                        )

                        traceback.print_exc()

                # -------------------------------------
                # GRAD-CAM WITH RESNET50
                # -------------------------------------

                resnet_model = models.get("ResNet50")

                if (
                    resnet_model is not None
                    and GRADCAM_AVAILABLE
                ):

                    try:

                        print("[GRAD-CAM] Membuat visualisasi...")

                        filename = (
                            f"gradcam_{uuid.uuid4().hex}.png"
                        )

                        output_path = (
                            UPLOAD_DIR / filename
                        )

                        generate_gradcam(

                            image=image,

                            model=resnet_model,

                            output_path=output_path

                        )

                        if output_path.exists():

                            gradcam_url = url_for(
                                "static",
                                filename=f"uploads/{filename}"
                            )

                            print(
                                "[SUCCESS] Grad-CAM berhasil dibuat."
                            )

                        else:

                            print(
                                "[WARNING] File Grad-CAM tidak ditemukan."
                            )

                    except Exception as exc:

                        print(
                            f"[GRAD-CAM ERROR] {exc}"
                        )

                        traceback.print_exc()

                        # Prediksi tetap ditampilkan
                        error = (
                            "Prediksi berhasil, tetapi visualisasi "
                            "Grad-CAM gagal dibuat: "
                            + str(exc)
                        )

                elif resnet_model is None:

                    print(
                        "[WARNING] ResNet50 tidak tersedia untuk Grad-CAM."
                    )

                elif not GRADCAM_AVAILABLE:

                    print(
                        "[WARNING] Modul Grad-CAM belum tersedia."
                    )

                if not results and error is None:

                    error = (
                        "Tidak ada model yang berhasil melakukan prediksi."
                    )

            except UnidentifiedImageError:

                error = (
                    "File tidak dapat dikenali sebagai gambar. "
                    "Gunakan JPG, JPEG, atau PNG."
                )

            except Exception as exc:

                error = (
                    "Gambar tidak dapat diproses: "
                    + str(exc)
                )

                traceback.print_exc()

    # =================================================
    # 8. RENDER HTML TEMPLATE
    # =================================================

    return render_template(

        "index.html",

        results=results,

        error=error,

        gradcam_url=gradcam_url

    )


# =====================================================
# 9. HEALTH CHECK
# =====================================================

@app.route("/health")
def health():

    return {

        "application": "FlowerInsight AI",

        "status": "running",

        "models": {

            name: model is not None

            for name, model in models.items()

        },

        "gradcam": GRADCAM_AVAILABLE

    }


# =====================================================
# 10. RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       FLOWERINSIGHT AI SERVER")
    print("====================================")

    print("ResNet50:", models["ResNet50"] is not None)

    print("MobileNetV2:", models["MobileNetV2"] is not None)

    print("Grad-CAM:", GRADCAM_AVAILABLE)

    print("\nDashboard:")
    print("http://127.0.0.1:5000")

    print("====================================\n")

    app.run(

        host="0.0.0.0",

        port=int(os.environ.get("PORT", 5000)),

        debug=False,

        use_reloader=False

    )
