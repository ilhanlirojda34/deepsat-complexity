"""results/runs.csv'den tabloları ve grafikleri üretir (rapor için).

Çalıştırma: python -m scripts.analyze
Çıktı: results/analysis/ (CSV + Markdown tablolar, PNG grafikler, kalite raporu)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ANALYSIS_DIR, ENVIRONMENT_JSON, INFERENCE_PASSES, MODEL_NAMES, RUNS_CSV  # noqa: E402

MODEL_LABELS = {"mlp": "MLP", "small_cnn": "Small CNN", "medium_cnn": "Medium CNN", "deep_cnn": "Deep CNN"}
# Renk-körlüğü doğrulamasından geçmiş kategorik palet, sabit sıra; şekil ikincil kodlama
MODEL_COLORS = {"mlp": "#257de0", "small_cnn": "#f47230", "medium_cnn": "#00b894", "deep_cnn": "#f2a600"}
MODEL_MARKERS = {"mlp": "o", "small_cnn": "s", "medium_cnn": "^", "deep_cnn": "D"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
IDLE_COLOR = "#b3b3b3"

FIGURE_DPI = 300
FULL_DATA_FRACTION = 1.0
HIGH_VARIATION_PERCENT = 10  # bu değerin üstünde değişkenlik katsayısı olan grup raporlanır
CLOCK_DROP_RATIO = 0.9  # koşumun ortalama SM saati, tüm koşumların medyanının bu oranının altındaysa yavaşlama şüphesi
HOT_GPU_CELSIUS = 87

J_PER_KJ = 1e3
MS_PER_S = 1e3
MJ_PER_J = 1e3
FLOPS_PER_GFLOP = 1e9
FLOPS_PER_TFLOP = 1e12
SAMPLES_PER_THOUSAND = 1e3
JOULES_PER_KWH = 3.6e6

# (sütun, etiket, ölçek, ondalık) - özet tablodaki metrikler
SUMMARY_METRICS = (
    ("train_time_s", "Train time (s)", 1, 1),
    ("train_total_energy_j", "Train energy (kJ)", 1 / J_PER_KJ, 2),
    ("train_net_energy_j", "Train net energy (kJ)", 1 / J_PER_KJ, 2),
    ("train_peak_vram_mb", "Train peak VRAM (MB)", 1, 0),
    ("process_peak_ram_mb", "Peak RAM (MB)", 1, 0),
    ("infer_ms_per_image", "Inference (µs/img)", MS_PER_S, 2),
    ("infer_energy_per_image_mj", "Inference energy (mJ/img)", 1, 3),
    ("accuracy", "Accuracy", 1, 4),
    ("macro_f1", "Macro-F1", 1, 4),
)


def load_runs() -> pd.DataFrame:
    runs = pd.read_csv(RUNS_CSV)
    runs["infer_energy_per_image_mj"] = runs["infer_total_energy_j"] / runs["n_test"] * MJ_PER_J
    runs["train_flops_total"] = runs["train_flops_per_sample"] * runs["n_train"] * runs["epochs"]
    runs["train_achieved_flops"] = runs["train_flops_total"] / runs["train_time_s"]
    runs["train_arithmetic_intensity"] = runs["train_flops_per_sample"] / runs["train_bytes_per_sample"]
    runs["model"] = pd.Categorical(runs["model"], categories=MODEL_NAMES, ordered=True)
    return runs


def mean_std(runs: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    grouped = runs.groupby(["model", "fraction"], observed=True)
    summary = grouped[columns].agg(["mean", "std"])
    summary["runs"] = grouped.size()
    summary["n_train"] = grouped["n_train"].first()
    return summary


def write_summary_tables(runs: pd.DataFrame) -> pd.DataFrame:
    columns = [column for column, *_ in SUMMARY_METRICS]
    summary = mean_std(runs, columns)
    summary.to_csv(ANALYSIS_DIR / "summary_mean_std.csv")

    rows = []
    for (model, fraction), values in summary.iterrows():
        row = {"Model": MODEL_LABELS[model], "Train size": f"{int(values['n_train'].iloc[0]):,}", "Runs": int(values["runs"].iloc[0])}
        for column, label, scale, decimals in SUMMARY_METRICS:
            row[label] = f"{values[(column, 'mean')] * scale:.{decimals}f} ± {values[(column, 'std')] * scale:.{decimals}f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    (ANALYSIS_DIR / "summary_mean_std.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    return summary


def scaling_exponent(runs: pd.DataFrame, model: str, column: str) -> float:
    """log(metrik) = b * log(n) + c eğimi: b ~ 1 ise maliyet veri boyutuyla doğrusal (O(n)) büyür."""
    model_runs = runs[runs["model"] == model]
    slope, _ = np.polyfit(np.log(model_runs["n_train"]), np.log(model_runs[column]), 1)
    return float(slope)


def write_complexity_table(runs: pd.DataFrame, environment: dict) -> pd.DataFrame:
    peak_flops = environment["gpu_peak_fp32_tflops"] * FLOPS_PER_TFLOP
    bandwidth = environment["gpu_memory_bandwidth_gb_per_s"] * 1e9
    ridge_point = peak_flops / bandwidth
    full = runs[runs["fraction"] == FULL_DATA_FRACTION]
    rows = []
    for model in MODEL_NAMES:
        model_runs = full[full["model"] == model]
        intensity = model_runs["train_arithmetic_intensity"].iloc[0]
        achieved = model_runs["train_achieved_flops"].mean()
        rows.append({
            "model": MODEL_LABELS[model],
            "parameters": int(model_runs["parameters"].iloc[0]),
            "forward_MFLOPs_per_image": 2 * model_runs["forward_macs"].iloc[0] / 1e6,
            "train_TFLOPs_total_100pct": model_runs["train_flops_total"].iloc[0] / FLOPS_PER_TFLOP,
            "train_time_s_100pct": model_runs["train_time_s"].mean(),
            "achieved_TFLOPs_per_s": achieved / FLOPS_PER_TFLOP,
            "percent_of_fp32_peak": 100 * achieved / peak_flops,
            "arithmetic_intensity_FLOP_per_byte": intensity,
            "roofline_bound": "memory" if intensity < ridge_point else "compute",
            "attainable_TFLOPs_per_s": min(peak_flops, intensity * bandwidth) / FLOPS_PER_TFLOP,
            "time_scaling_exponent": scaling_exponent(runs, model, "train_time_s"),
            "energy_scaling_exponent": scaling_exponent(runs, model, "train_total_energy_j"),
            "vram_scaling_exponent": scaling_exponent(runs, model, "train_peak_vram_mb"),
        })
    table = pd.DataFrame(rows)
    table.to_csv(ANALYSIS_DIR / "complexity_vs_measured.csv", index=False)
    (ANALYSIS_DIR / "complexity_vs_measured.md").write_text(
        table.to_markdown(index=False, floatfmt=".3g"), encoding="utf-8"
    )
    return table


def write_green_ai_table(runs: pd.DataFrame) -> None:
    full = runs[runs["fraction"] == FULL_DATA_FRACTION].groupby("model", observed=True)
    table = pd.DataFrame({
        "Macro-F1": full["macro_f1"].mean(),
        "Train energy (kJ)": full["train_total_energy_j"].mean() / J_PER_KJ,
        "Train energy per sample-epoch (mJ)": (
            full["train_total_energy_j"].mean() / (full["n_train"].first() * full["epochs"].first()) * MJ_PER_J
        ),
        "Macro-F1 per kJ": full["macro_f1"].mean() / (full["train_total_energy_j"].mean() / J_PER_KJ),
        "Inference energy (mJ/img)": full["infer_energy_per_image_mj"].mean(),
        "CO2 per training run (g)": full["train_co2_g"].mean(),
        "GPU share of energy (%)": 100 * full["train_gpu_energy_j"].mean() / full["train_total_energy_j"].mean(),
    })
    table.index = [MODEL_LABELS[model] for model in table.index]
    table.to_csv(ANALYSIS_DIR / "green_ai_metrics.csv")
    # infer_* sütunları geçiş başına; deneyde her koşumda INFERENCE_PASSES geçiş yapıldı
    total_co2 = runs["train_co2_g"].sum() + runs["infer_co2_g"].sum() * INFERENCE_PASSES
    total_energy_kwh = (
        runs["train_total_energy_j"].sum() + runs["infer_total_energy_j"].sum() * INFERENCE_PASSES
    ) / JOULES_PER_KWH
    footer = (
        f"\n\nWhole experiment ({len(runs)} runs): {total_energy_kwh:.3f} kWh measured, "
        f"{total_co2:.0f} g CO2 at the Türkiye grid intensity."
    )
    (ANALYSIS_DIR / "green_ai_metrics.md").write_text(table.to_markdown(floatfmt=".4g") + footer, encoding="utf-8")


def write_quality_report(runs: pd.DataFrame) -> None:
    lines = ["# Measurement quality report", ""]
    grouped = runs.groupby(["model", "fraction"], observed=True)["train_time_s"]
    variation = 100 * grouped.std() / grouped.mean()
    noisy = variation[variation > HIGH_VARIATION_PERCENT]
    lines.append(f"Groups with train-time coefficient of variation > {HIGH_VARIATION_PERCENT}%: {len(noisy)}")
    lines += [f"- {MODEL_LABELS[model]}, fraction {fraction}: CV {cv:.1f}%" for (model, fraction), cv in noisy.items()]

    # Anlık en düşük saat, ölçüm penceresinin başı/sonundaki geçişleri yakaladığı için ortalama saat kullanılır
    median_clock = runs["train_gpu_sm_clock_mean_mhz"].median()
    throttled = runs[runs["train_gpu_sm_clock_mean_mhz"] < CLOCK_DROP_RATIO * median_clock]
    hot = runs[runs["train_gpu_temp_max_c"] >= HOT_GPU_CELSIUS]
    lines += ["", f"Runs whose mean SM clock fell below {CLOCK_DROP_RATIO:.0%} of the median ({median_clock:.0f} MHz): {len(throttled)}"]
    lines += [f"- {row.model} fraction={row.fraction} seed={row.seed}: mean {row.train_gpu_sm_clock_mean_mhz:.0f} MHz" for row in throttled.itertuples()]
    lines += ["", f"Runs with GPU temperature >= {HOT_GPU_CELSIUS}°C: {len(hot)}"]
    lines += [f"- {row.model} fraction={row.fraction} seed={row.seed}: {row.train_gpu_temp_max_c:.0f}°C" for row in hot.itertuples()]
    negative = runs[runs["infer_net_energy_j"] < 0]
    lines += ["", f"Runs with negative net inference energy (shorter than sensor resolution): {len(negative)}"]
    text = "\n".join(lines)
    (ANALYSIS_DIR / "quality_report.md").write_text(text, encoding="utf-8")
    print(text)


def style_axis(axis, x_label: str, y_label: str) -> None:
    axis.set_xlabel(x_label, color=TEXT_SECONDARY)
    axis.set_ylabel(y_label, color=TEXT_SECONDARY)
    axis.tick_params(which="both", colors=TEXT_SECONDARY, labelsize=8)
    axis.grid(True, color=GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)


DEFAULT_LABEL_OFFSET = (6, 4, "left")


def label_points(axis, points: dict[str, tuple[float, float]], offsets: dict | None = None) -> None:
    """Doğrudan etiket; çakışan noktalar için model başına (dx, dy, hizalama) verilebilir."""
    offsets = offsets or {}
    for model, (x_value, y_value) in points.items():
        dx, dy, alignment = offsets.get(model, DEFAULT_LABEL_OFFSET)
        axis.annotate(MODEL_LABELS[model], (x_value, y_value), xytext=(dx, dy), textcoords="offset points",
                      ha=alignment, fontsize=8, color=TEXT_PRIMARY)


def save(figure, name: str) -> None:
    figure.savefig(ANALYSIS_DIR / f"{name}.png", dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_scaling(summary: pd.DataFrame) -> None:
    panels = (
        ("train_time_s", "Training time (s)", 1),
        ("train_total_energy_j", "Training energy, GPU+CPU (kJ)", 1 / J_PER_KJ),
        ("train_peak_vram_mb", "Peak VRAM, training (MB)", 1),
        ("macro_f1", "Macro-F1 (test)", 1),
    )
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for axis, (column, label, scale) in zip(axes.flat, panels):
        for model in MODEL_NAMES:
            values = summary.loc[model]
            axis.errorbar(values["n_train"] / SAMPLES_PER_THOUSAND, values[(column, "mean")] * scale,
                          yerr=values[(column, "std")] * scale, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                          markersize=5, linewidth=2, capsize=3, label=MODEL_LABELS[model])
        style_axis(axis, "Training samples (thousands)", label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save(figure, "fig1_scaling_with_data_size")


def plot_tradeoff(runs: pd.DataFrame) -> None:
    full = runs[runs["fraction"] == FULL_DATA_FRACTION].groupby("model", observed=True)
    figure, axis = plt.subplots(figsize=(4.6, 3.4))
    points = {}
    for model in MODEL_NAMES:
        energy = full.get_group(model)["train_total_energy_j"] / J_PER_KJ
        score = full.get_group(model)["macro_f1"]
        axis.errorbar(energy.mean(), score.mean(), xerr=energy.std(), yerr=score.std(), color=MODEL_COLORS[model],
                      marker=MODEL_MARKERS[model], markersize=7, capsize=3, linestyle="none", elinewidth=1.5)
        points[model] = (energy.mean(), score.mean())
    label_points(axis, points)
    axis.set_xscale("log")
    style_axis(axis, "Training energy, GPU+CPU (kJ, log scale)", "Macro-F1 (test)")
    axis.set_title("Performance vs energy cost (100% data)", fontsize=9, color=TEXT_PRIMARY)
    save(figure, "fig2_performance_energy_tradeoff")


def plot_inference(runs: pd.DataFrame) -> None:
    full = runs[runs["fraction"] == FULL_DATA_FRACTION].groupby("model", observed=True)
    figure, axis = plt.subplots(figsize=(4.6, 3.4))
    points = {}
    for model in MODEL_NAMES:
        group = full.get_group(model)
        mflops = 2 * group["forward_macs"].iloc[0] / 1e6
        latency = group["infer_ms_per_image"] * MS_PER_S
        axis.errorbar(mflops, latency.mean(), yerr=latency.std(), color=MODEL_COLORS[model],
                      marker=MODEL_MARKERS[model], markersize=7, capsize=3, linestyle="none", elinewidth=1.5)
        points[model] = (mflops, latency.mean())
    label_points(axis, points)
    axis.set_xscale("log")
    axis.set_yscale("log")
    style_axis(axis, "Theoretical forward cost (MFLOPs / image)", "Measured inference time (µs / image)")
    axis.set_title("Inference: theory vs measurement (batch 1024)", fontsize=9, color=TEXT_PRIMARY)
    save(figure, "fig3_inference_theory_vs_measured")


def plot_roofline(complexity: pd.DataFrame, environment: dict) -> None:
    peak = environment["gpu_peak_fp32_tflops"] * 1e3  # GFLOP/s
    bandwidth = environment["gpu_memory_bandwidth_gb_per_s"]
    intensities = np.logspace(-1, 3, 200)
    figure, axis = plt.subplots(figsize=(4.8, 3.6))
    axis.plot(intensities, np.minimum(peak, intensities * bandwidth), color=TEXT_PRIMARY, linewidth=1.5)
    axis.annotate(f"FP32 peak {peak / 1e3:.1f} TFLOP/s", (intensities[-1], peak), xytext=(-4, 4),
                  textcoords="offset points", ha="right", fontsize=7, color=TEXT_SECONDARY)
    axis.annotate(f"Memory bandwidth {bandwidth:.0f} GB/s", (intensities[0], intensities[0] * bandwidth),
                  xytext=(10, -4), textcoords="offset points", fontsize=7, color=TEXT_SECONDARY)
    points = {}
    for model, row in zip(MODEL_NAMES, complexity.itertuples()):
        achieved = row.achieved_TFLOPs_per_s * 1e3
        axis.scatter(row.arithmetic_intensity_FLOP_per_byte, achieved, color=MODEL_COLORS[model],
                     marker=MODEL_MARKERS[model], s=50, edgecolors="white", linewidths=1.5, zorder=3)
        points[model] = (row.arithmetic_intensity_FLOP_per_byte, achieved)
    label_points(axis, points, offsets={"medium_cnn": (-6, 6, "right"), "deep_cnn": (6, -12, "left")})
    axis.set_xscale("log")
    axis.set_yscale("log")
    style_axis(axis, "Arithmetic intensity (FLOP / byte, analytical)", "Achieved training throughput (GFLOP/s)")
    axis.set_title("Roofline: RTX 5060 Laptop GPU, FP32 training", fontsize=9, color=TEXT_PRIMARY)
    save(figure, "fig4_roofline")


def plot_energy_breakdown(runs: pd.DataFrame) -> None:
    """Eğitim enerjisinin bileşenleri: boşta taban güç, GPU ve CPU'nun yük kaynaklı payı (%100 veri)."""
    full = runs[runs["fraction"] == FULL_DATA_FRACTION].groupby("model", observed=True)
    idle = (full["idle_gpu_power_w"].mean() + full["idle_cpu_power_w"].mean()) * full["train_time_s"].mean()
    gpu_dynamic = full["train_gpu_energy_j"].mean() - full["idle_gpu_power_w"].mean() * full["train_time_s"].mean()
    cpu_dynamic = full["train_cpu_energy_j"].mean() - full["idle_cpu_power_w"].mean() * full["train_time_s"].mean()
    parts = pd.DataFrame({"GPU (load)": gpu_dynamic, "CPU (load)": cpu_dynamic, "Idle baseline": idle}).clip(lower=0)
    shares = 100 * parts.div(parts.sum(axis=1), axis=0)
    colors = {"GPU (load)": MODEL_COLORS["mlp"], "CPU (load)": MODEL_COLORS["small_cnn"], "Idle baseline": IDLE_COLOR}

    figure, axis = plt.subplots(figsize=(4.8, 2.8))
    labels = [MODEL_LABELS[model] for model in shares.index]
    left = np.zeros(len(shares))
    for part in shares.columns:
        axis.barh(labels, shares[part], left=left, color=colors[part], edgecolor="white", linewidth=2, label=part, height=0.6)
        left += shares[part].to_numpy()
    for position, total in enumerate(full["train_total_energy_j"].mean() / J_PER_KJ):
        axis.annotate(f"{total:.1f} kJ", (100, position), xytext=(4, 0), textcoords="offset points",
                      va="center", fontsize=7, color=TEXT_SECONDARY)
    axis.set_xlim(0, 100)
    axis.invert_yaxis()
    style_axis(axis, "Share of training energy (%)", "")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, fontsize=7)
    save(figure, "fig5_energy_breakdown")


def plot_time_vs_flops(summary: pd.DataFrame, runs: pd.DataFrame) -> None:
    flops = runs.groupby(["model", "fraction"], observed=True)["train_flops_total"].first()
    figure, axis = plt.subplots(figsize=(4.8, 3.6))
    for model in MODEL_NAMES:
        values = summary.loc[model]
        axis.errorbar(flops.loc[model] / FLOPS_PER_TFLOP, values[("train_time_s", "mean")],
                      yerr=values[("train_time_s", "std")], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                      markersize=5, linewidth=2, capsize=3, label=MODEL_LABELS[model])
    axis.set_xscale("log")
    axis.set_yscale("log")
    style_axis(axis, "Theoretical training cost (TFLOPs)", "Measured training time (s)")
    axis.legend(frameon=False, fontsize=7)
    axis.set_title("Training: theoretical cost vs measured time", fontsize=9, color=TEXT_PRIMARY)
    save(figure, "fig6_training_theory_vs_measured")


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    environment = json.loads(ENVIRONMENT_JSON.read_text(encoding="utf-8"))
    runs = load_runs()
    summary = write_summary_tables(runs)
    complexity = write_complexity_table(runs, environment)
    write_green_ai_table(runs)
    write_quality_report(runs)
    plot_scaling(summary)
    plot_tradeoff(runs)
    plot_inference(runs)
    plot_roofline(complexity, environment)
    plot_energy_breakdown(runs)
    plot_time_vs_flops(summary, runs)
    print(f"\nTablolar ve grafikler: {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
