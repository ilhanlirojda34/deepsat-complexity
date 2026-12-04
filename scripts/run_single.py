"""Tek bir (model, veri oranı, seed) koşumunu ölçüp sonuç satırını CSV'ye ekler.

Her koşum ayrı süreçte çalışmalıdır (scripts.run_all bunu yapar): peak RAM/VRAM ve CUDA başlatma
maliyeti koşumlar arasında karışmasın diye.
Örnek: python -m scripts.run_single --model deep_cnn --fraction 0.25 --seed 0
Hızlı deneme: python -m scripts.run_single --model mlp --fraction 0.01 --epochs 1 --output results/smoke.csv
"""
import argparse
import gc
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    INFERENCE_BATCH_SIZE,
    INFERENCE_PASSES,
    LEARNING_RATE,
    MODEL_NAMES,
    NUM_CLASSES,
    RUNS_CSV,
    WARMUP_STEPS,
)
from src.data import load_channel_statistics, load_labels, load_split, stratified_subset_indices
from src.measurement import BYTES_PER_MB, ResourceMeter, current_ram_mb, open_gpu_handle, process_peak_ram_mb
from src.models import build_model
from src.results import append_run
from src.training import classification_metrics, predict, train_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def warm_up(model_name, images, labels, statistics, seed) -> None:
    """CUDA/cuDNN başlatma maliyetini ölçüm dışında tutmak için atılacak bir modelle birkaç adım çalıştırır."""
    set_seed(seed)
    throwaway_model = build_model(model_name).to(images.device)
    warmup_samples = WARMUP_STEPS * BATCH_SIZE
    train_model(
        throwaway_model,
        images[:warmup_samples],
        labels[:warmup_samples],
        statistics,
        epochs=1,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        seed=seed,
    )
    predict(throwaway_model, images[:warmup_samples], statistics, INFERENCE_BATCH_SIZE)
    torch.cuda.synchronize()


def run_experiment(model_name: str, fraction: float, seed: int, epochs: int) -> dict:
    torch.backends.cudnn.benchmark = False  # algoritma seçimi koşumdan koşuma süreyi oynatmasın
    device = torch.device("cuda")
    gpu_handle = open_gpu_handle()
    statistics = load_channel_statistics(device)

    subset_indices = stratified_subset_indices(load_labels("train"), fraction, seed)
    train_images, train_labels = load_split("train", device, subset_indices)
    test_images, test_labels = load_split("test", device)
    gc.collect()
    ram_after_data_mb = current_ram_mb()
    vram_after_data_mb = torch.cuda.memory_allocated() / BYTES_PER_MB

    warm_up(model_name, train_images, train_labels, statistics, seed)

    set_seed(seed)
    model = build_model(model_name).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with ResourceMeter(gpu_handle) as training_meter:
        torch.cuda.synchronize()
        start = perf_counter()
        final_train_loss = train_model(
            model,
            train_images,
            train_labels,
            statistics,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            seed=seed,
        )
        torch.cuda.synchronize()
        training_seconds = perf_counter() - start
    train_peak_vram_mb = torch.cuda.max_memory_allocated() / BYTES_PER_MB

    torch.cuda.reset_peak_memory_stats()
    with ResourceMeter(gpu_handle) as inference_meter:
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(INFERENCE_PASSES):
            predictions = predict(model, test_images, statistics, INFERENCE_BATCH_SIZE)
        torch.cuda.synchronize()
        inference_seconds_per_pass = (perf_counter() - start) / INFERENCE_PASSES
    infer_peak_vram_mb = torch.cuda.max_memory_allocated() / BYTES_PER_MB

    metrics = classification_metrics(predictions, test_labels, NUM_CLASSES)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "fraction": fraction,
        "seed": seed,
        "n_train": len(train_images),
        "parameters": parameters,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "train_time_s": training_seconds,
        "train_energy_j": training_meter.energy_joules,
        "train_gpu_power_w": training_meter.mean_power_watts,
        "train_gpu_util_pct": training_meter.mean_gpu_utilization,
        "train_cpu_util_pct": training_meter.mean_cpu_utilization,
        "train_peak_vram_mb": train_peak_vram_mb,
        "train_peak_rss_mb": training_meter.peak_rss_mb,
        "infer_time_s_per_pass": inference_seconds_per_pass,
        "infer_ms_per_image": inference_seconds_per_pass / len(test_images) * 1000,
        "infer_energy_j_per_pass": inference_meter.energy_joules / INFERENCE_PASSES,
        "infer_gpu_power_w": inference_meter.mean_power_watts,
        "infer_peak_vram_mb": infer_peak_vram_mb,
        "infer_peak_rss_mb": inference_meter.peak_rss_mb,
        "vram_after_data_mb": vram_after_data_mb,
        "ram_after_data_mb": ram_after_data_mb,
        "process_peak_ram_mb": process_peak_ram_mb(),
        "final_train_loss": final_train_loss,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }
    for class_name, class_f1 in zip(CLASS_NAMES, metrics["f1_per_class"]):
        row[f"f1_{class_name}"] = class_f1
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--fraction", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", type=Path, default=RUNS_CSV)
    arguments = parser.parse_args()

    row = run_experiment(arguments.model, arguments.fraction, arguments.seed, arguments.epochs)
    append_run(arguments.output, row)
    print(
        f"{row['model']} fraction={row['fraction']} seed={row['seed']} n_train={row['n_train']} | "
        f"train {row['train_time_s']:.1f} s, {row['train_energy_j']:.0f} J, {row['train_gpu_power_w']:.1f} W, "
        f"VRAM {row['train_peak_vram_mb']:.0f} MB | "
        f"infer {row['infer_ms_per_image']:.4f} ms/img | "
        f"acc {row['accuracy']:.4f}, macro-F1 {row['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
