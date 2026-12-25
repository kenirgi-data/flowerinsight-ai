
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from common import IMAGE_DIR, MODEL_DIR, RESULT_DIR, IMG_SIZE


def main():

    # Memuat model ResNet50
    model_path = MODEL_DIR / "resnet50.keras"

    if not model_path.exists():
        raise FileNotFoundError("Model ResNet50 belum tersedia.")

    model = tf.keras.models.load_model(model_path)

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

    # Membuat feature extractor dari backbone
    feature_model = tf.keras.Model(
        inputs=base.input,
        outputs=[conv_layer.output, base.output]
    )

    # Mengambil contoh gambar
    image_path = IMAGE_DIR / "image_00001.jpg"

    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)

    original_image = np.array(img)
    image_array = original_image.astype(np.float32)

    # Preprocessing ResNet50
    x = tf.keras.applications.resnet50.preprocess_input(
        image_array.copy()
    )
    x = tf.convert_to_tensor(x[None, ...])

    # Menghitung Grad-CAM
    with tf.GradientTape() as tape:

        conv_output, base_output = feature_model(
            x, training=False
        )

        predictions = base_output

        # Melewati layer klasifikasi setelah backbone
        for layer in model.layers[model.layers.index(base) + 1:]:
            predictions = layer(predictions, training=False)

        class_id = tf.argmax(predictions[0])
        class_score = predictions[:, class_id]

    gradients = tape.gradient(class_score, conv_output)

    weights = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    cam = tf.reduce_sum(
        conv_output[0] * weights, axis=-1
    )

    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-8)

    cam = tf.image.resize(
        cam[..., tf.newaxis], IMG_SIZE
    ).numpy().squeeze()

    # Menampilkan dan menyimpan hasil
    RESULT_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(7, 7))
    plt.imshow(original_image)
    plt.imshow(cam, cmap="jet", alpha=0.4)

    plt.title(
        f"Grad-CAM - Prediksi Kategori {int(class_id) + 1}"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "gradcam_resnet50.png",
        dpi=160
    )

    plt.show()

    print("Grad-CAM berhasil dibuat!")
    print("Prediksi kategori:", int(class_id) + 1)


if __name__ == "__main__":
    main()
