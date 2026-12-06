"""SAT-6 yükleme ve stratified, iç içe eğitim alt kümeleri.

Görüntüler uint8 olarak GPU'ya taşınır (tüm eğitim seti yaklaşık 1 GB). float32'ye çevirme ve
normalizasyon batch başına yapılır. Augmentation yoktur.
"""
import json
from typing import NamedTuple

import numpy as np
import torch

from src.config import NUM_CLASSES, PREPARED_DATA_DIR


class ChannelStatistics(NamedTuple):
    mean: torch.Tensor  # (1, 4, 1, 1), [0, 1] ölçeğinde
    std: torch.Tensor


def load_labels(split: str) -> torch.Tensor:
    return torch.from_numpy(np.load(PREPARED_DATA_DIR / f"{split}_labels.npy")).long()


def load_split(
    split: str, device: torch.device, indices: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 görüntüler (N, 4, 28, 28) ve etiketler, hedef cihazda.

    indices verilirse sadece o örnekler diskten okunur (RAM'e tüm set yüklenmez).
    İndeksler sıralanır; eğitimde zaten her epoch'ta karıştırılır.
    """
    # Alt küme seçilecekse sadece o satırlar diskten okunur; tüm set okunacaksa yazılabilir kopya yüklenir
    images = np.load(PREPARED_DATA_DIR / f"{split}_images.npy", mmap_mode="r" if indices is not None else None)
    labels = load_labels(split)
    if indices is not None:
        indices = torch.sort(indices).values
        images = images[indices.numpy()]
        labels = labels[indices]
    channels_last = torch.from_numpy(np.ascontiguousarray(images)).to(device)
    return channels_last.permute(0, 3, 1, 2).contiguous(), labels.to(device)


def load_channel_statistics(device: torch.device) -> ChannelStatistics:
    """Tüm eğitim setinden hesaplanmış kanal ortalaması/std'si (tüm koşumlarda aynıdır)."""
    with open(PREPARED_DATA_DIR / "channel_statistics.json") as file:
        raw = json.load(file)
    return ChannelStatistics(
        mean=torch.tensor(raw["mean"], device=device).view(1, -1, 1, 1),
        std=torch.tensor(raw["std"], device=device).view(1, -1, 1, 1),
    )


def normalize(images: torch.Tensor, statistics: ChannelStatistics) -> torch.Tensor:
    """uint8 batch'i standardize edilmiş float32'ye çevirir (ikisi de aynı cihazda olmalı)."""
    return (images.float().div_(255) - statistics.mean) / statistics.std


def stratified_subset_indices(labels: torch.Tensor, fraction: float, seed: int) -> torch.Tensor:
    """Her sınıftan aynı oranda örnek seçer (sınıf dağılımı korunur).

    Sınıf içi karıştırma sadece seed'e bağlıdır, fraction'a değil. Bu yüzden aynı seed için
    %25 ⊂ %50 ⊂ %100 olur ve modeller arasında aynı alt küme kullanılır.
    """
    generator = torch.Generator().manual_seed(seed)
    selected: list[torch.Tensor] = []
    for class_id in range(NUM_CLASSES):
        class_indices = (labels == class_id).nonzero(as_tuple=True)[0]
        shuffled = class_indices[torch.randperm(len(class_indices), generator=generator)]
        selected.append(shuffled[: round(len(class_indices) * fraction)])
    return torch.cat(selected)
