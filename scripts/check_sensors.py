"""Ölçüm sensörlerinin bu makinede çalıştığını doğrular (deneyden önce bir kez çalıştır).

LibreHardwareMonitor yönetici olarak açık ve Remote Web Server çalışıyor olmalı.
Çalıştırma: python -m scripts.check_sensors
"""
import time

import psutil
import pynvml
import torch

from src.config import CPU_PACKAGE_POWER_SENSOR, CPU_TEMPERATURE_SENSOR
from src.hardware_monitor import HardwareMonitorError, read_sensors
from src.measurement import ResourceMeter, open_gpu_handle

IDLE_SECONDS = 3
LOAD_SECONDS = 5
MATRIX_SIZE = 4096
WARMUP_ITERATIONS = 5
MIN_LOAD_TO_IDLE_RATIO = 1.5


def main() -> None:
    print(f"torch {torch.__version__} | CUDA kullanılabilir: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0)}")
    gpu_handle = open_gpu_handle()
    try:
        print(f"NVML güç: {pynvml.nvmlDeviceGetPowerUsage(gpu_handle) / 1000:.1f} W, "
              f"sıcaklık: {pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)}°C, "
              f"SM saat: {pynvml.nvmlDeviceGetClockInfo(gpu_handle, pynvml.NVML_CLOCK_SM)} MHz")
    except pynvml.NVMLError as error:
        print(f"HATA: GPU sensörü okunamadı ({error}). Bu çıktıyı Claude'a gönder.")
        return
    try:
        readings = read_sensors((CPU_PACKAGE_POWER_SENSOR, CPU_TEMPERATURE_SENSOR))
    except HardwareMonitorError as error:
        print(f"HATA: {error}")
        return
    print(f"LibreHardwareMonitor CPU paket gücü: {readings[CPU_PACKAGE_POWER_SENSOR]:.1f} W, "
          f"sıcaklık: {readings[CPU_TEMPERATURE_SENSOR]:.1f}°C")
    print(f"Windows peak working set sayacı var mı: {hasattr(psutil.Process().memory_info(), 'peak_wset')}")

    with ResourceMeter(gpu_handle) as idle_meter:
        time.sleep(IDLE_SECONDS)

    matrix = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device="cuda")
    # İlk çağrılar kütüphane yükleme/başlatma yüzünden çok yavaş olabilir, ölçüm dışında kalsın
    for _ in range(WARMUP_ITERATIONS):
        matrix @ matrix
    torch.cuda.synchronize()

    iterations = 0
    with ResourceMeter(gpu_handle) as load_meter:
        end_time = time.perf_counter() + LOAD_SECONDS
        while time.perf_counter() < end_time:
            matrix @ matrix
            torch.cuda.synchronize()
            iterations += 1

    print(f"Boşta: GPU {idle_meter.mean_gpu_power_watts:.1f} W, CPU {idle_meter.mean_cpu_power_watts:.1f} W")
    print(
        f"Yükte: GPU {load_meter.mean_gpu_power_watts:.1f} W (%{load_meter.mean_gpu_utilization:.0f} kullanım, "
        f"{load_meter.mean_gpu_sm_clock_mhz:.0f} MHz, max {load_meter.max_gpu_temperature:.0f}°C), "
        f"CPU {load_meter.mean_cpu_power_watts:.1f} W, {iterations} matris çarpımı / {load_meter.duration_seconds:.1f} s"
    )
    if load_meter.mean_gpu_power_watts > MIN_LOAD_TO_IDLE_RATIO * idle_meter.mean_gpu_power_watts:
        print("SONUÇ: tüm sensörler çalışıyor, deneye hazır.")
    else:
        print("UYARI: GPU gücü yükle belirgin değişmedi. Güç modunu/şarjı kontrol et, değişmezse çıktıyı Claude'a gönder.")


if __name__ == "__main__":
    main()
