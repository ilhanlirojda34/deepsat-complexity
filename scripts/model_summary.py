"""Her model için parametre sayısı ve ileri geçiş MAC sayısını yazdırır (rapor tablosu için).

MAC sadece Conv2d ve Linear katmanlarını sayar; BatchNorm/ReLU/MaxPool maliyeti ihmal edilebilir.
Çalıştırma (proje kökünden): python -m scripts.model_summary
"""
import torch
from torch import nn

from src.config import IMAGE_SIZE, INPUT_CHANNELS, MODEL_NAMES
from src.models import build_model

BYTES_PER_PARAMETER = 4  # float32





def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_forward_macs(model: nn.Module) -> int:
    """Tek bir görüntü için ileri geçişteki çarpma-toplama sayısı."""
    total_macs = 0

    def count_conv(module: nn.Conv2d, _inputs, output: torch.Tensor) -> None:
        nonlocal total_macs
        macs_per_output_value = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        total_macs += output.numel() * macs_per_output_value

    def count_linear(module: nn.Linear, _inputs, _output: torch.Tensor) -> None:
        nonlocal total_macs
        total_macs += module.in_features * module.out_features

    handles = []
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            handles.append(layer.register_forward_hook(count_conv))
        elif isinstance(layer, nn.Linear):
            handles.append(layer.register_forward_hook(count_linear))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE))
    for handle in handles:
        handle.remove()
    return total_macs


def main() -> None:
    print(f"{'model':<12}{'parameters':>14}{'size (MB)':>12}{'MACs/image':>16}")
    for name in MODEL_NAMES:
        model = build_model(name)
        parameters = count_parameters(model)
        size_mb = parameters * BYTES_PER_PARAMETER / 1e6
        print(f"{name:<12}{parameters:>14,}{size_mb:>12.2f}{count_forward_macs(model):>16,}")


if __name__ == "__main__":
    main()
