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
    ENVIRONMENT_JSON,
    EPOCHS,
    INFERENCE_BATCH_SIZE,
    INFERENCE_PASSES,
    LEARNING_RATE,
    MODEL_NAMES,
    RUNS_CSV,
    SEEDS,
    TRAIN_FRACTIONS,
)
from src.results import completed_run_keys


def describe_environment() -> dict:
    gpu = torch.cuda.get_device_properties(0)
    return {
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": gpu.name,
        "gpu_vram_total_gb": round(gpu.total_memory / 2**30, 1),
        "nvidia_driver": pynvml.nvmlSystemGetDriverVersion(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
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
    print("Tüm koşumlar bitti.")


if __name__ == "__main__":
    main()
