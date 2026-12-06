"""Modellerin teorik maliyeti: parametre sayısı, ileri geçiş MAC sayısı ve tahmini bellek trafiği.

Bellek trafiği analitik bir alt tahmindir (önbellek etkileri yok): her katman girdisini okur, çıktısını
yazar; ağırlıklar batch başına bir kez okunur. Roofline analizindeki aritmetik yoğunluk buradan gelir.
"""
from typing import NamedTuple

import torch
from torch import nn

from src.config import IMAGE_SIZE, INPUT_CHANNELS

BYTES_PER_FLOAT32 = 4
FLOPS_PER_MAC = 2
# Geri yayılım, ileri geçişin yaklaşık iki katı işlem yapar (girdi ve ağırlık gradyanları): toplam ~3x
TRAINING_COST_MULTIPLIER = 3
# Flatten bir görünüm (view) döndürür, veri taşımaz
_ZERO_COPY_LAYERS = (nn.Flatten,)


class ModelComplexity(NamedTuple):
    parameters: int
    forward_macs: int  # görüntü başına
    forward_activation_bytes: int  # görüntü başına okunan + yazılan aktivasyon baytı
    parameter_bytes: int  # batch başına bir kez okunan ağırlık baytı

    def forward_bytes_per_sample(self, batch_size: int) -> float:
        return self.forward_activation_bytes + self.parameter_bytes / batch_size

    def training_flops_per_sample(self) -> int:
        return FLOPS_PER_MAC * self.forward_macs * TRAINING_COST_MULTIPLIER

    def training_bytes_per_sample(self, batch_size: int) -> float:
        return self.forward_bytes_per_sample(batch_size) * TRAINING_COST_MULTIPLIER

    def training_arithmetic_intensity(self, batch_size: int) -> float:
        """FLOP / bayt: düşükse model bellek bant genişliğiyle, yüksekse işlem gücüyle sınırlıdır."""
        return self.training_flops_per_sample() / self.training_bytes_per_sample(batch_size)


def analyze_model(model: nn.Module) -> ModelComplexity:
    macs = 0
    activation_elements = 0

    def on_forward(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        nonlocal macs, activation_elements
        if isinstance(module, nn.Conv2d):
            per_output = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
            macs += output.numel() * per_output
        elif isinstance(module, nn.Linear):
            macs += module.in_features * module.out_features
        if not isinstance(module, _ZERO_COPY_LAYERS):
            activation_elements += inputs[0].numel() + output.numel()

    leaf_modules = [module for module in model.modules() if not list(module.children())]
    handles = [module.register_forward_hook(on_forward) for module in leaf_modules]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE))
    for handle in handles:
        handle.remove()

    parameters = sum(parameter.numel() for parameter in model.parameters())
    return ModelComplexity(
        parameters=parameters,
        forward_macs=macs,
        forward_activation_bytes=activation_elements * BYTES_PER_FLOAT32,
        parameter_bytes=parameters * BYTES_PER_FLOAT32,
    )
