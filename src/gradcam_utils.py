
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path


def generate_gradcam(image, model, output_path):
    """
    Membuat visualisasi Grad-CAM dari gambar yang diunggah pengguna.

    Parameters:
        image: PIL Image
        model: Model ResNet50 yang sudah dilatih
        output_path: Lokasi penyimpanan gambar Grad-CAM

    Returns:
        Path gambar Grad-CAM yang berhasil dibuat.
    """

    # Mengambil backbone ResNet50
    base = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    # Mencari layer konvolusi terakhir
    conv_layer = next(
        layer for layer in reversed(base.layers)
        if isinstance(layer, tf.keras.layers.Conv2D)
    )

    # Membuat feature extractor
    feature_model = tf.keras.Model(
        inputs=base.input,
        outputs=[conv_layer.output, base.output]
    )

    # Menyiapkan gambar
    img = image.convert("RGB").resize((224, 224))

    original_image = np.asarray(img, dtype=np.float32)

    # Preprocessing ResNet50
    x = tf.keras.applications.resnet50.preprocess_input(
        original_image.copy()
    )

    x = tf.convert_to_tensor(x[None, ...])

    # Menghitung Grad-CAM
    with tf.GradientTape() as tape:

        conv_output, base_output = feature_model(
            x, training=False
        )

        predictions = base_output

        # Melewati layer klasifikasi setelah backbone
        base_index = model.layers.index(base)

        for layer in model.layers[base_index + 1:]:

            predictions = layer(
                predictions,
                training=False
            )

        class_id = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, class_id]

    # Menghitung gradien
    gradients = tape.gradient(
        class_score,
        conv_output
    )

    if gradients is None:
        raise RuntimeError(
            "Gradien tidak ditemukan. Periksa arsitektur model."
        )

    # Menghitung bobot feature map
    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    cam = tf.reduce_sum(
        conv_output[0] * weights,
        axis=-1
    )

    # Normalisasi heatmap
    cam = tf.maximum(cam, 0)

    cam = cam / (
        tf.reduce_max(cam) + 1e-8
    )

    cam = tf.image.resize(
        cam[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze()

    # Menyimpan visualisasi
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(7, 7))

    plt.imshow(
        original_image.astype(np.uint8)
    )

    plt.imshow(
        cam,
        cmap="jet",
        alpha=0.4
    )

    plt.title(
        f"Grad-CAM - Category {int(class_id.numpy()) + 1}"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    return {
        "path": str(output_path),
        "category": int(class_id.numpy()) + 1,
        "confidence": float(
            tf.reduce_max(predictions[0]).numpy() * 100
        )
    }
