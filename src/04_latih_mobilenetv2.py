import tensorflow as tf
from common import load_metadata, MODEL_DIR
from train_utils import make_dataset, build_model

def main():
    labels, split = load_metadata()
    train = make_dataset(split["train"], labels, True, "mobilenetv2")
    val = make_dataset(split["val"], labels, False, "mobilenetv2")
    model = build_model("mobilenetv2")
    MODEL_DIR.mkdir(exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "mobilenetv2.keras", monitor="val_accuracy",
            save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True)
    ]
    model.fit(train, validation_data=val, epochs=20, callbacks=callbacks)
    model.save(MODEL_DIR / "mobilenetv2.keras")
if __name__ == "__main__":
    main()
