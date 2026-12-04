"""Eğitim döngüsü, tahmin ve sınıflandırma metrikleri."""
import torch
from torch import nn

from src.data import ChannelStatistics, normalize


def train_model(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    statistics: ChannelStatistics,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> float:
    """Sabit epoch sayısı, early stopping yok. Son epoch'un ortalama loss'unu döndürür."""
    device = images.device
    shuffle_generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(images), generator=shuffle_generator).to(device)
        epoch_loss = torch.zeros((), device=device)
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            logits = model(normalize(images[batch_indices], statistics))
            loss = loss_function(logits, labels[batch_indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(batch_indices)
    return float(epoch_loss / len(images))


@torch.inference_mode()
def predict(
    model: nn.Module, images: torch.Tensor, statistics: ChannelStatistics, batch_size: int
) -> torch.Tensor:
    model.eval()
    batches = [
        model(normalize(images[start : start + batch_size], statistics)).argmax(dim=1)
        for start in range(0, len(images), batch_size)
    ]
    return torch.cat(batches)


def classification_metrics(predictions: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict:
    """Accuracy ile macro precision/recall/F1 ve sınıf başına F1 (sınıflar dengesiz olduğu için macro)."""
    confusion = torch.bincount(labels * num_classes + predictions, minlength=num_classes**2)
    confusion = confusion.reshape(num_classes, num_classes).double()
    true_positive = confusion.diag()
    precision = true_positive / confusion.sum(dim=0).clamp(min=1)
    recall = true_positive / confusion.sum(dim=1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {
        "accuracy": float(true_positive.sum() / confusion.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "f1_per_class": f1.tolist(),
    }
