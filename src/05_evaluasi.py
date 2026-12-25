import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from common import load_metadata, MODEL_DIR, RESULT_DIR
from train_utils import make_dataset

def main():
    labels, split = load_metadata()
    y_true = labels[split["test"]]
    rows = []
    RESULT_DIR.mkdir(exist_ok=True)
    for name in ("resnet50", "mobilenetv2"):
        path = MODEL_DIR / f"{name}.keras"
        if not path.exists():
            print(f"Model {path.name} belum ada; lewati.")
            continue
        model = tf.keras.models.load_model(path)
        test = make_dataset(split["test"], labels, False, name)
        probs = model.predict(test)
        pred = np.argmax(probs, axis=1)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, pred, average="macro", zero_division=0)
        rows.append({
            "Model": name, "Akurasi": accuracy_score(y_true, pred),
            "Presisi_Macro": p, "Recall_Macro": r, "F1_Macro": f1
        })
        report = classification_report(y_true, pred, output_dict=True,
                                       zero_division=0)
        pd.DataFrame(report).transpose().to_csv(
            RESULT_DIR / f"laporan_{name}.csv")
        np.save(RESULT_DIR / f"prediksi_{name}.npy", pred)
        np.save(RESULT_DIR / f"probabilitas_{name}.npy", probs)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(RESULT_DIR / "perbandingan_model.csv", index=False)
        print(df.to_string(index=False))
    else:
        print("Belum ada model tersimpan. Jalankan pelatihan terlebih dahulu.")
if __name__ == "__main__":
    main()
