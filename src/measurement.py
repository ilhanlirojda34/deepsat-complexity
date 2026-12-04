"""Kaynak ölçümü: GPU gücü/enerjisi (NVML), GPU ve CPU kullanımı, RAM."""
import threading
import time

import numpy as np
import psutil
import pynvml

from src.config import SAMPLE_INTERVAL_SECONDS

BYTES_PER_MB = 2**20


def open_gpu_handle(gpu_index: int = 0):
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByIndex(gpu_index)


def current_ram_mb() -> float:
    return psutil.Process().memory_info().rss / BYTES_PER_MB


def process_peak_ram_mb() -> float:
    """Süreç başından beri en yüksek çalışma kümesi (Windows). Diğer sistemlerde anlık RSS."""
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / BYTES_PER_MB


class ResourceMeter:
    """with bloğu boyunca arka plan thread'iyle GPU gücü, kullanım ve RSS örnekler.

    Enerji = örneklenen GPU güç eğrisinin zamana göre trapez integrali (E = P_ort x T).
    Sadece GPU enerjisi ölçülür; Windows'ta CPU enerji sayacına (RAPL) erişim yoktur.
    """

    def __init__(self, gpu_handle, interval_seconds: float = SAMPLE_INTERVAL_SECONDS) -> None:
        self._gpu_handle = gpu_handle
        self._interval_seconds = interval_seconds
        self._process = psutil.Process()
        self._stop_requested = threading.Event()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)
        self._error: Exception | None = None
        self._timestamps: list[float] = []
        self._power_watts: list[float] = []
        self._gpu_utilization: list[float] = []
        self._cpu_utilization: list[float] = []
        self._rss_mb: list[float] = []

    def _take_sample(self) -> None:
        self._timestamps.append(time.perf_counter())
        self._power_watts.append(pynvml.nvmlDeviceGetPowerUsage(self._gpu_handle) / 1000)
        self._gpu_utilization.append(pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle).gpu)
        self._cpu_utilization.append(psutil.cpu_percent(interval=None))
        self._rss_mb.append(self._process.memory_info().rss / BYTES_PER_MB)

    def _sample_until_stopped(self) -> None:
        try:
            while not self._stop_requested.is_set():
                self._take_sample()
                self._stop_requested.wait(self._interval_seconds)
        except Exception as error:  # thread'de kaybolmasın, __exit__ yeniden fırlatır
            self._error = error

    def __enter__(self) -> "ResourceMeter":
        psutil.cpu_percent(interval=None)  # ilk çağrı sadece referans noktası koyar
        self._thread.start()
        return self

    def __exit__(self, *_exception_info) -> None:
        self._stop_requested.set()
        self._thread.join()
        if self._error is not None:
            raise self._error
        self._take_sample()

    @property
    def duration_seconds(self) -> float:
        return self._timestamps[-1] - self._timestamps[0]

    @property
    def energy_joules(self) -> float:
        power = np.asarray(self._power_watts)
        elapsed = np.diff(np.asarray(self._timestamps))
        return float(np.sum((power[1:] + power[:-1]) / 2 * elapsed))

    @property
    def mean_power_watts(self) -> float:
        return self.energy_joules / self.duration_seconds

    @property
    def mean_gpu_utilization(self) -> float:
        return float(np.mean(self._gpu_utilization))

    @property
    def mean_cpu_utilization(self) -> float:
        return float(np.mean(self._cpu_utilization))

    @property
    def peak_rss_mb(self) -> float:
        return max(self._rss_mb)
