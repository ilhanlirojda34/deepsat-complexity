"""Kaynak ölçümü: GPU gücü/sıcaklığı/saat hızı (NVML), CPU paket gücü/sıcaklığı (LibreHardwareMonitor),
CPU/GPU kullanımı ve RAM (psutil)."""
import threading
import time

import numpy as np
import psutil
import pynvml

from src.config import (
    CPU_PACKAGE_POWER_SENSOR,
    CPU_TEMPERATURE_SENSOR,
    HARDWARE_MONITOR_POLL_SECONDS,
    SAMPLE_INTERVAL_SECONDS,
)
from src.hardware_monitor import read_sensors

BYTES_PER_MB = 2**20
JOULES_PER_KWH = 3.6e6
_CPU_SENSORS = (CPU_PACKAGE_POWER_SENSOR, CPU_TEMPERATURE_SENSOR)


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
    """with bloğu boyunca arka plan thread'iyle kaynakları örnekler.

    GPU enerjisi: NVML güç eğrisinin trapez integrali (~20 örnek/s).
    CPU enerjisi: LibreHardwareMonitor paket gücü ortalaması x süre (E = P_ort x T); LHM sensörleri
    yaklaşık saniyede bir güncellediği için integral yerine ortalama kullanılır.
    """

    def __init__(self, gpu_handle) -> None:
        self._gpu_handle = gpu_handle
        self._process = psutil.Process()
        self._stop_requested = threading.Event()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)
        self._error: Exception | None = None
        self._next_cpu_poll = 0.0
        self._timestamps: list[float] = []
        self._gpu_power_watts: list[float] = []
        self._gpu_utilization: list[float] = []
        self._gpu_temperature: list[float] = []
        self._gpu_sm_clock_mhz: list[float] = []
        self._cpu_utilization: list[float] = []
        self._rss_mb: list[float] = []
        self._cpu_power_watts: list[float] = []
        self._cpu_temperature: list[float] = []

    def _take_sample(self, force_cpu_poll: bool = False) -> None:
        now = time.perf_counter()
        handle = self._gpu_handle
        self._timestamps.append(now)
        self._gpu_power_watts.append(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000)
        self._gpu_utilization.append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        self._gpu_temperature.append(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        self._gpu_sm_clock_mhz.append(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        self._cpu_utilization.append(psutil.cpu_percent(interval=None))
        self._rss_mb.append(self._process.memory_info().rss / BYTES_PER_MB)
        if force_cpu_poll or now >= self._next_cpu_poll:
            readings = read_sensors(_CPU_SENSORS)
            self._cpu_power_watts.append(readings[CPU_PACKAGE_POWER_SENSOR])
            self._cpu_temperature.append(readings[CPU_TEMPERATURE_SENSOR])
            self._next_cpu_poll = now + HARDWARE_MONITOR_POLL_SECONDS

    def _sample_until_stopped(self) -> None:
        try:
            while not self._stop_requested.is_set():
                self._take_sample()
                self._stop_requested.wait(SAMPLE_INTERVAL_SECONDS)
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
        self._take_sample(force_cpu_poll=True)

    @property
    def duration_seconds(self) -> float:
        return self._timestamps[-1] - self._timestamps[0]

    @property
    def gpu_energy_joules(self) -> float:
        power = np.asarray(self._gpu_power_watts)
        elapsed = np.diff(np.asarray(self._timestamps))
        return float(np.sum((power[1:] + power[:-1]) / 2 * elapsed))

    @property
    def mean_gpu_power_watts(self) -> float:
        return self.gpu_energy_joules / self.duration_seconds

    @property
    def mean_cpu_power_watts(self) -> float:
        return float(np.mean(self._cpu_power_watts))

    @property
    def cpu_energy_joules(self) -> float:
        return self.mean_cpu_power_watts * self.duration_seconds

    @property
    def mean_gpu_utilization(self) -> float:
        return float(np.mean(self._gpu_utilization))

    @property
    def mean_cpu_utilization(self) -> float:
        return float(np.mean(self._cpu_utilization))

    @property
    def max_gpu_temperature(self) -> float:
        return float(np.max(self._gpu_temperature))

    @property
    def max_cpu_temperature(self) -> float:
        return float(np.max(self._cpu_temperature))

    @property
    def mean_gpu_sm_clock_mhz(self) -> float:
        return float(np.mean(self._gpu_sm_clock_mhz))

    @property
    def min_gpu_sm_clock_mhz(self) -> float:
        return float(np.min(self._gpu_sm_clock_mhz))

    @property
    def peak_rss_mb(self) -> float:
        return max(self._rss_mb)
