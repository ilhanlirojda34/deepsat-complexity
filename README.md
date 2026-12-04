# SAT-6 (DeepSat) Time–Space–Energy–Performance Analysis

MLP, Small CNN, Medium CNN ve Deep CNN modellerinin SAT-6 hava görüntüleri üzerinde eğitim/inference süresi,
peak RAM/VRAM, enerji tüketimi ve başarı açısından karşılaştırılması.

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

GPU doğrulama:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Veri

Kaggle `crawford/deepsat-sat6` zip'ini `data/` içine aç (sonuç: `data/archive/*.csv`), sonra bir kez çalıştır:

```powershell
python -m scripts.prepare_sat6
```

## Model özeti

```powershell
python -m scripts.model_summary
```

## Yapı

- `src/config.py` — ortak sabitler (seed, epoch, batch size, veri oranları)
- `src/models.py` — dört model
- `src/data.py` — SAT-6 yükleme, stratified iç içe alt kümeler
- `scripts/` — çalıştırılabilir betikler
- `results/` — ham deney çıktıları (CSV)
