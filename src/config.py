"""Tüm deneylerde ortak ve sabit olan ayarlar. Modeller arasında sadece mimari değişir."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "archive"  # Kaggle'dan inen ham dosyalar
PREPARED_DATA_DIR = PROJECT_ROOT / "data" / "sat6"  # scripts.prepare_sat6 çıktısı
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
ENVIRONMENT_JSON = RESULTS_DIR / "environment.json"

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

SAMPLE_INTERVAL_SECONDS = 0.05  # güç/kullanım/RAM örnekleme aralığı
COOLDOWN_SECONDS = 30  # koşumlar arası bekleme (GPU soğusun)
