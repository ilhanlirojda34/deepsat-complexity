# SAT-6 (DeepSat) Time–Space–Energy–Performance Analysis

MLP, Small CNN, Medium CNN ve Deep CNN modellerinin SAT-6 hava görüntüleri üzerinde eğitim/inference süresi,
peak RAM/VRAM, enerji tüketimi (GPU + CPU) ve sınıflandırma başarısı açısından karşılaştırılması.
Ek analizler: roofline modeli (teorik maliyet ile ölçülen hız ilişkisi) ve Green AI metrikleri
(Türkiye şebekesine göre CO₂).

## Kurulum (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

PyTorch'u https://pytorch.org/get-started/locally/ adresindeki seçiciyle kur
(Windows + Pip + CUDA). RTX 50 serisi için CUDA 12.8 veya üstü build gerekir.

```powershell
pip install -r requirements.txt
```

## CPU güç ölçümü

Windows'ta CPU enerji sayacına (RAPL) Python'dan erişilemediği için CPU paket gücü
[LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) ile okunur:
programı **yönetici olarak** aç, `Options -> Remote Web Server -> Run` işaretle.
Kod `http://localhost:8085/data.json` adresinden okur. Deney boyunca açık kalmalıdır.

## Veri

Kaggle `crawford/deepsat-sat6` zip'ini `data/` içine aç (sonuç: `data/archive/*.csv`), sonra bir kez çalıştır:

```powershell
python -m scripts.prepare_sat6
```

## Çalıştırma sırası

```powershell
python -m scripts.check_sensors     # sensörler çalışıyor mu
python -m scripts.model_summary     # teorik maliyet tablosu
python -m scripts.run_all           # 60 koşum (4 model x 3 veri oranı x 5 seed), yarıda kalırsa devam eder
python -m scripts.analyze           # tablolar ve grafikler -> results/analysis/
```

## Yapı

- `src/config.py` — ortak sabitler (seed, epoch, batch size, veri oranları, sensör ayarları)
- `src/models.py` — dört model
- `src/complexity.py` — parametre, MAC, bellek trafiği ve aritmetik yoğunluk (teorik maliyet)
- `src/data.py` — SAT-6 yükleme, stratified iç içe alt kümeler
- `src/training.py` — eğitim döngüsü, tahmin, metrikler
- `src/measurement.py` — süre, güç, enerji, sıcaklık, saat hızı, RAM ölçümü
- `src/hardware_monitor.py` — LibreHardwareMonitor istemcisi (CPU gücü)
- `src/results.py` — sonuç CSV'si
- `scripts/` — çalıştırılabilir betikler
- `results/` — ham deney çıktıları (`runs.csv`, `environment.json`) ve `analysis/`

## Ölçüm notları

- Hassasiyet saf FP32'dir (TF32 kapalı), roofline'daki FP32 tepe değeriyle karşılaştırılabilir olsun diye.
- Net enerji = toplam enerji − (koşum öncesi ölçülen boşta güç × süre).
- Bellek trafiği analitik bir tahmindir (önbellek etkileri yok); aritmetik yoğunluk buna göre hesaplanır.
