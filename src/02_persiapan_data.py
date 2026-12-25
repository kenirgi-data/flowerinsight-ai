import json
import numpy as np
from common import load_metadata, RESULT_DIR

def main():
    labels, splits = load_metadata()
    RESULT_DIR.mkdir(exist_ok=True)
    manifest = {}
    for name, ids in splits.items():
        manifest[name] = [
            {"image_index": int(i), "label": int(labels[i])}
            for i in ids
        ]
        print(f"{name}: {len(ids)} gambar, {len(np.unique(labels[ids]))} kelas")
    out = RESULT_DIR / "manifest_pembagian.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Manifest disimpan:", out)
    print("Catatan: pembagian resmi dipertahankan; tidak dilakukan oversampling.")
if __name__ == "__main__":
    main()
