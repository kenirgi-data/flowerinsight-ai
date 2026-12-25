import tensorflow as tf
import numpy as np
from common import IMAGE_DIR, IMG_SIZE, BATCH_SIZE, SEED, image_path

AUTOTUNE = tf.data.AUTOTUNE

def make_dataset(indices, labels, training=False, model_name="resnet50"):
    paths = np.array([image_path(int(i)) for i in indices])
    y = labels[indices].astype("int32")
    ds = tf.data.Dataset.from_tensor_slices((paths, y))

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32)
        if model_name == "resnet50":
            image = tf.keras.applications.resnet50.preprocess_input(image)
        else:
            image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, label

    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    if training:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
        ds = ds.shuffle(1024, seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

def build_model(name):
    if name == "resnet50":
        base = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet",
            input_shape=(224, 224, 3))
    else:
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet",
            input_shape=(224, 224, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(102, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    return model
