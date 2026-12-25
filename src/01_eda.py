from collections import Counter
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from common import IMAGE_DIR, load_metadata, image_path, RESULT_DIR

def main():
    labels, splits = load_metadata()
    paths = sorted(IMAGE_DIR.glob("*.jpg"))
    print("Jumlah gambar:", len(paths))
    print("Jumlah label:", len(labels))
    print("Jumlah kategori unik:", len(set(labels.tolist())))
    print("Pembagian resmi:", {k: len(v) for k, v in splits.items()})
    print("Total split:", sum(len(v) for v in splits.values()))

    valid, broken, missing = 0, [], []
    for i in range(len(labels)):
        p = IMAGE_DIR / f"image_{i+1:05d}.jpg"
        if not p.exists():
            missing.append(p.name)
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            valid += 1
        except (UnidentifiedImageError, OSError, ValueError):
            broken.append(p.name)
    print(f"Gambar valid: {valid}; rusak: {len(broken)}; hilang: {len(missing)}")

    counts = Counter((labels + 1).tolist())
    xs = sorted(counts)
    ys = [counts[x] for x in xs]
    print("Jumlah minimum per kelas:", min(ys))
    print("Jumlah maksimum per kelas:", max(ys))
    print("Rata-rata per kelas:", round(sum(ys)/len(ys), 2))

    RESULT_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(16, 5))
    plt.bar(xs, ys)
    plt.xlabel("ID kategori")
    plt.ylabel("Jumlah gambar")
    plt.title("Distribusi 102 Kategori Oxford Flowers")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "distribusi_kategori.png", dpi=160)
    plt.show()

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, idx in zip(axes.flat, range(12)):
        with Image.open(image_path(idx)) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"Kategori {labels[idx]+1}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "contoh_gambar.png", dpi=160)
    plt.show()

if __name__ == "__main__":
    main()
