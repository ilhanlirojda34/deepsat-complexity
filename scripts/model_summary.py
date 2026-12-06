"""Her model için teorik maliyet tablosu (rapordaki karmaşıklık analizi için).

Çalıştırma (proje kökünden): python -m scripts.model_summary
"""
from src.config import BATCH_SIZE, MODEL_NAMES
from src.complexity import analyze_model
from src.models import build_model

BYTES_PER_MB = 1e6


def main() -> None:
    print(
        f"{'model':<12}{'parameters':>12}{'size (MB)':>11}{'MACs/image':>14}"
        f"{'train FLOP/img':>16}{'train B/img':>14}{'AI (FLOP/B)':>13}"
    )
    for name in MODEL_NAMES:
        complexity = analyze_model(build_model(name))
        print(
            f"{name:<12}{complexity.parameters:>12,}{complexity.parameter_bytes / BYTES_PER_MB:>11.2f}"
            f"{complexity.forward_macs:>14,}{complexity.training_flops_per_sample():>16,}"
            f"{complexity.training_bytes_per_sample(BATCH_SIZE):>14,.0f}"
            f"{complexity.training_arithmetic_intensity(BATCH_SIZE):>13.1f}"
        )


if __name__ == "__main__":
    main()
