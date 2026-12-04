"""Kaggle'dan inen SAT-6 CSV dosyalarını bir kez hızlı yüklenen .npy dosyalarına çevirir.

Çalıştırma (proje kökünden): python -m scripts.prepare_sat6
Girdi : data/archive/{X,y}_{train,test}_sat6.csv  (başlıksız; X satırı 28*28*4 = 3136 değer, y one-hot)
Çıktı : data/sat6/{train,test}_{images,labels}.npy ve channel_statistics.json
"""
import json

import numpy as np
import pandas as pd

from src.config import IMAGE_SIZE, INPUT_CHANNELS, NUM_CLASSES, PREPARED_DATA_DIR, RAW_DATA_DIR

CHUNK_ROWS = 10_000


def _assert_height_width_channel_order(flat_rows: np.ndarray) -> None:
    """CSV satırı (28, 28, 4) sırasında olmalı. Yanlışsa komşu pikseller birbirine benzemez."""
    sample = flat_rows[:1000].astype(np.int16)
    as_hwc = sample.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, INPUT_CHANNELS)
    as_chw = sample.reshape(-1, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    hwc_neighbor_difference = np.abs(np.diff(as_hwc, axis=2)).mean()
    chw_neighbor_difference = np.abs(np.diff(as_chw, axis=3)).mean()
    if hwc_neighbor_difference >= chw_neighbor_difference:
        raise ValueError(
            "Piksel sırası (28, 28, 4) görünmüyor "
            f"(HWC fark={hwc_neighbor_difference:.1f}, CHW fark={chw_neighbor_difference:.1f}). "
            "Bu çıktıyı Claude'a gönder."
        )


def read_images(csv_path) -> np.ndarray:
    chunks = []
    for chunk_index, chunk in enumerate(pd.read_csv(csv_path, header=None, dtype=np.uint8, chunksize=CHUNK_ROWS)):
        flat_rows = chunk.to_numpy()
        if flat_rows.shape[1] != IMAGE_SIZE * IMAGE_SIZE * INPUT_CHANNELS:
            raise ValueError(f"{csv_path.name}: beklenmeyen sütun sayısı {flat_rows.shape[1]}")
        if chunk_index == 0:
            _assert_height_width_channel_order(flat_rows)
        chunks.append(flat_rows.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, INPUT_CHANNELS))
    return np.concatenate(chunks)


def read_labels(csv_path) -> np.ndarray:
    one_hot = pd.read_csv(csv_path, header=None, dtype=np.uint8).to_numpy()
    if one_hot.shape[1] != NUM_CLASSES or not (one_hot.sum(axis=1) == 1).all():
        raise ValueError(f"{csv_path.name}: etiketler {NUM_CLASSES} sütunlu one-hot değil")
    return one_hot.argmax(axis=1).astype(np.uint8)


def compute_channel_statistics(images: np.ndarray) -> tuple[list[float], list[float]]:
    """Kanal başına ortalama ve std, [0, 1] ölçeğinde."""
    pixel_sum = np.zeros(INPUT_CHANNELS)
    squared_sum = np.zeros(INPUT_CHANNELS)
    pixel_count = len(images) * IMAGE_SIZE * IMAGE_SIZE
    for start in range(0, len(images), CHUNK_ROWS):
        pixels = images[start : start + CHUNK_ROWS].reshape(-1, INPUT_CHANNELS).astype(np.float64)
        pixel_sum += pixels.sum(axis=0)
        squared_sum += (pixels**2).sum(axis=0)
    mean = pixel_sum / pixel_count
    std = np.sqrt(squared_sum / pixel_count - mean**2)
    return (mean / 255).tolist(), (std / 255).tolist()


def main() -> None:
    PREPARED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        images = read_images(RAW_DATA_DIR / f"X_{split}_sat6.csv")
        labels = read_labels(RAW_DATA_DIR / f"y_{split}_sat6.csv")
        if len(images) != len(labels):
            raise ValueError(f"{split}: görüntü sayısı ({len(images)}) etiket sayısıyla ({len(labels)}) uyuşmuyor")
        np.save(PREPARED_DATA_DIR / f"{split}_images.npy", images)
        np.save(PREPARED_DATA_DIR / f"{split}_labels.npy", labels)
        print(f"{split}: images {images.shape}, class counts {np.bincount(labels, minlength=NUM_CLASSES).tolist()}")
        if split == "train":
            mean, std = compute_channel_statistics(images)
            (PREPARED_DATA_DIR / "channel_statistics.json").write_text(json.dumps({"mean": mean, "std": std}))
            print(f"channel mean {mean}\nchannel std  {std}")
    print("\nsat6annotations.csv:")
    print((RAW_DATA_DIR / "sat6annotations.csv").read_text())


if __name__ == "__main__":
    main()
