"""Dört karşılaştırma modeli.

CNN'ler aynı aileden: Conv(3x3)-BatchNorm-ReLU blokları + MaxPool(2) + tek Linear sınıflandırıcı.
Aralarındaki fark sadece derinlik ve genişlik, böylece karşılaştırma adil kalır.
"""
from torch import nn

from src.config import IMAGE_SIZE, INPUT_CHANNELS, MODEL_NAMES, NUM_CLASSES

# Her eleman: (çıkış kanalı sayısı, bloktaki konvolüsyon sayısı)
_CNN_BLOCKS = {
    "small_cnn": ((32, 1), (64, 1)),
    "medium_cnn": ((64, 1), (128, 1), (256, 1)),
    "deep_cnn": ((64, 2), (128, 2), (256, 2), (512, 2)),
}


def _conv_block(in_channels: int, out_channels: int, num_convs: int) -> list[nn.Module]:
    layers: list[nn.Module] = []
    for conv_index in range(num_convs):
        layers += [
            nn.Conv2d(
                in_channels if conv_index == 0 else out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,  # BatchNorm bias'ı zaten karşılıyor
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    layers.append(nn.MaxPool2d(2))
    return layers


def _build_cnn(blocks: tuple[tuple[int, int], ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_channels = INPUT_CHANNELS
    for out_channels, num_convs in blocks:
        layers += _conv_block(in_channels, out_channels, num_convs)
        in_channels = out_channels
    final_spatial_size = IMAGE_SIZE // 2 ** len(blocks)
    layers += [nn.Flatten(), nn.Linear(in_channels * final_spatial_size**2, NUM_CLASSES)]
    return nn.Sequential(*layers)


def _build_mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(INPUT_CHANNELS * IMAGE_SIZE * IMAGE_SIZE, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, NUM_CLASSES),
    )


def build_model(name: str) -> nn.Sequential:
    if name == "mlp":
        return _build_mlp()
    if name in _CNN_BLOCKS:
        return _build_cnn(_CNN_BLOCKS[name])
    raise ValueError(f"Unknown model '{name}'. Expected one of {MODEL_NAMES}.")
