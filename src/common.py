from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "OxfordFlowers102"
IMAGE_DIR = DATA_DIR / "jpg"
LABEL_FILE = DATA_DIR / "imagelabels.mat"
SPLIT_FILE = DATA_DIR / "setid.mat"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def load_metadata():
    for p in (IMAGE_DIR, LABEL_FILE, SPLIT_FILE):
        if not p.exists():
            raise FileNotFoundError(f"Berkas/folder tidak ditemukan: {p}")
    labels = loadmat(LABEL_FILE)["labels"].reshape(-1).astype("int32") - 1
    split = loadmat(SPLIT_FILE)
    ids = {
        "train": split["trnid"].reshape(-1).astype("int32") - 1,
        "val": split["valid"].reshape(-1).astype("int32") - 1,
        "test": split["tstid"].reshape(-1).astype("int32") - 1,
    }
    return labels, ids

def image_path(index):
    return str(IMAGE_DIR / f"image_{index + 1:05d}.jpg")
