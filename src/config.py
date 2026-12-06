"""Tüm deneylerde ortak ve sabit olan ayarlar. Modeller arasında sadece mimari değişir."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "archive"  # Kaggle'dan inen ham dosyalar
PREPARED_DATA_DIR = PROJECT_ROOT / "data" / "sat6"  # scripts.prepare_sat6 çıktısı
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
ENVIRONMENT_JSON = RESULTS_DIR / "environment.json"
ANALYSIS_DIR = RESULTS_DIR / "analysis"

# one-hot sütun sırası (sat6annotations.csv ile aynı)
CLASS_NAMES = ("building", "barren_land", "trees", "grassland", "road", "water")
NUM_CLASSES = len(CLASS_NAMES)
INPUT_CHANNELS = 4  # kırmızı, yeşil, mavi, yakın kızılötesi
IMAGE_SIZE = 28

MODEL_NAMES = ("mlp", "small_cnn", "medium_cnn", "deep_cnn")
TRAIN_FRACTIONS = (0.25, 0.5, 1.0)
SEEDS = (0, 1, 2, 3, 4)

EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 1e-3

INFERENCE_BATCH_SIZE = 1024
INFERENCE_PASSES = 5  # test setinin üzerinden kaç kez geçilip ortalama alınacak (kısa süreleri ölçülebilir yapar)
WARMUP_STEPS = 10  # ölçüm öncesi atılacak model ile yapılan eğitim adımı sayısı

SAMPLE_INTERVAL_SECONDS = 0.05  # NVML (GPU) güç/kullanım/RAM örnekleme aralığı
HARDWARE_MONITOR_POLL_SECONDS = 0.5  # LibreHardwareMonitor (CPU gücü/sıcaklığı) okuma aralığı
IDLE_BASELINE_SECONDS = 5  # her koşum öncesi boşta güç ölçüm süresi
COOLDOWN_SECONDS = 30  # koşumlar arası bekleme (GPU soğusun)

# LibreHardwareMonitor yerel web sunucusu (Options -> Remote Web Server -> Run, yönetici olarak)
HARDWARE_MONITOR_URL = "http://localhost:8085/data.json"
CPU_PACKAGE_POWER_SENSOR = "/amdcpu/0/power/0"
CPU_TEMPERATURE_SENSOR = "/amdcpu/0/temperature/2"  # Core (Tctl/Tdie)

# Türkiye elektrik şebekesi karbon yoğunluğu, Nisan 2025 - Mart 2026 (lowcarbonpower.org, Türkiye sayfası)
GRID_CARBON_INTENSITY_G_PER_KWH = 380
# RTX 5060 Laptop GPU bellek bant genişliği (NVIDIA RTX 50 Series Laptops resmi özellik tablosu)
GPU_MEMORY_BANDWIDTH_GB_PER_S = 384
CUDA_CORES_PER_SM = 128  # Blackwell; 26 SM x 128 = 3328 CUDA çekirdeği (NVIDIA özellik tablosu)
