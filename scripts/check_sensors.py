"""Ölçüm sensörlerinin bu makinede çalıştığını doğrular (bir kez çalıştır).

Çalıştırma: python -m scripts.check_sensors
"""
import time

import psutil
import pynvml
import torch

from src.measurement import ResourceMeter, open_gpu_handle

IDLE_SECONDS = 3
LOAD_SECONDS = 5
MATRIX_SIZE = 4096
WARMUP_ITERATIONS = 5


def main() -> None:
    print(f"torch {torch.__version__} | CUDA kullanılabilir: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0)}")
    gpu_handle = open_gpu_handle()
    try:
        print(f"NVML güç okuma: {pynvml.nvmlDeviceGetPowerUsage(gpu_handle) / 1000:.1f} W")
        print(f"NVML GPU kullanımı: %{pynvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu}")
    except pynvml.NVMLError as error:
        print(f"HATA: bu GPU güç/kullanım okumayı desteklemiyor ({error}). Bu çıktıyı Claude'a gönder.")
        return
    print(f"Windows peak working set sayacı var mı: {hasattr(psutil.Process().memory_info(), 'peak_wset')}")

    with ResourceMeter(gpu_handle) as idle_meter:
        time.sleep(IDLE_SECONDS)

    matrix = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device="cuda")
    # İlk çağrılar kütüphane yükleme/başlatma yüzünden çok yavaş olabilir, ölçüm dışında kalsın
    warmup_start = time.perf_counter()
    for _ in range(WARMUP_ITERATIONS):
        matrix @ matrix
    torch.cuda.synchronize()
    print(f"Isınma süresi: {time.perf_counter() - warmup_start:.1f} s")

    iterations = 0
    with ResourceMeter(gpu_handle) as load_meter:
        end_time = time.perf_counter() + LOAD_SECONDS
        while time.perf_counter() < end_time:
            matrix @ matrix
            torch.cuda.synchronize()
            iterations += 1

    print(f"Boşta: {idle_meter.mean_power_watts:.1f} W")
    print(
        f"Yükte: {load_meter.mean_power_watts:.1f} W, GPU kullanımı %{load_meter.mean_gpu_utilization:.0f}, "
        f"{iterations} matris çarpımı, "
        f"enerji {load_meter.energy_joules:.0f} J / {load_meter.duration_seconds:.1f} s"
    )
    if load_meter.mean_power_watts > 1.5 * idle_meter.mean_power_watts:
        print("SONUÇ: güç sensörü yük altında anlamlı biçimde değişiyor, enerji ölçümü kullanılabilir.")
    else:
        print("UYARI: güç yükle belirgin değişmedi. Güç modunu/şarjı kontrol et, değişmezse çıktıyı Claude'a gönder.")


if __name__ == "__main__":
    main()
