"""Tüm koşumları (model x veri oranı x seed) sırayla, her birini ayrı süreçte çalıştırır.

Çalıştırma: python -m scripts.run_all
Yarıda kalırsa aynı komutu tekrar çalıştır: results/runs.csv'de olan koşumlar atlanır.
"""
import argparse
import itertools
import json
import platform
import random
import subprocess
import sys
import time

import numpy as np
import psutil
import pynvml
import torch

from src.config import (
    BATCH_SIZE,
    COOLDOWN_SECONDS,
    CPU_PACKAGE_POWER_SENSOR,
    CUDA_CORES_PER_SM,
    ENVIRONMENT_JSON,
    EPOCHS,
    GPU_MEMORY_BANDWIDTH_GB_PER_S,
    GRID_CARBON_INTENSITY_G_PER_KWH,
    INFERENCE_BATCH_SIZE,
    INFERENCE_PASSES,
    LEARNING_RATE,
    MODEL_NAMES,
    RUNS_CSV,
    SEEDS,
    TRAIN_FRACTIONS,
)
from src.hardware_monitor import read_sensors
from src.results import completed_run_keys

FLOPS_PER_FMA = 2


def cpu_model_name() -> str:
    """Windows kayıt defterindeki tam işlemci adı; platform.processor() sadece aileyi verir."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def describe_environment() -> dict:
    gpu = torch.cuda.get_device_properties(0)
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    max_sm_clock_mhz = pynvml.nvmlDeviceGetMaxClockInfo(gpu_handle, pynvml.NVML_CLOCK_SM)
    cuda_cores = gpu.multi_processor_count * CUDA_CORES_PER_SM
    return {
        "os": platform.platform(),
        "cpu": cpu_model_name(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": gpu.name,
        "gpu_vram_total_gb": round(gpu.total_memory / 2**30, 1),
        "gpu_sm_count": gpu.multi_processor_count,
        "gpu_cuda_cores": cuda_cores,
        "gpu_max_sm_clock_mhz": max_sm_clock_mhz,
        "gpu_power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(gpu_handle) / 1000,
        "gpu_peak_fp32_tflops": FLOPS_PER_FMA * cuda_cores * max_sm_clock_mhz * 1e6 / 1e12,
        "gpu_memory_bandwidth_gb_per_s": GPU_MEMORY_BANDWIDTH_GB_PER_S,
        "nvidia_driver": pynvml.nvmlSystemGetDriverVersion(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "precision": "FP32 (TF32 disabled)",
        "grid_carbon_intensity_g_per_kwh": GRID_CARBON_INTENSITY_G_PER_KWH,
        "experiment": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "inference_batch_size": INFERENCE_BATCH_SIZE,
            "inference_passes": INFERENCE_PASSES,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cooldown", type=int, default=COOLDOWN_SECONDS, help="koşumlar arası bekleme (saniye)")
    arguments = parser.parse_args()

    # Saatlerce sürecek deneye başlamadan CPU güç sensörüne erişimi doğrula
    cpu_power = read_sensors((CPU_PACKAGE_POWER_SENSOR,))[CPU_PACKAGE_POWER_SENSOR]
    print(f"LibreHardwareMonitor bağlantısı tamam (CPU paket gücü {cpu_power:.1f} W).", flush=True)

    all_runs = list(itertools.product(MODEL_NAMES, TRAIN_FRACTIONS, SEEDS))
    random.Random(0).shuffle(all_runs)  # ısınma/ısı etkisi tek bir modele yüklenmesin
    completed = completed_run_keys(RUNS_CSV)
    pending = [run for run in all_runs if run not in completed]

    pynvml.nvmlInit()
    ENVIRONMENT_JSON.parent.mkdir(parents=True, exist_ok=True)
    ENVIRONMENT_JSON.write_text(json.dumps(describe_environment(), indent=2, ensure_ascii=False))

    print(f"{len(completed)} koşum zaten tamam, {len(pending)} koşum kaldı.", flush=True)
    for position, (model_name, fraction, seed) in enumerate(pending, start=1):
        print(f"[{position}/{len(pending)}] {model_name} fraction={fraction} seed={seed}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "scripts.run_single", "--model", model_name, "--fraction", str(fraction), "--seed", str(seed)],
            check=True,
        )
        time.sleep(arguments.cooldown)
    print("Tüm koşumlar bitti. Analiz için: python -m scripts.analyze")


if __name__ == "__main__":
    main()
