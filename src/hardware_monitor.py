"""LibreHardwareMonitor yerel web sunucusundan sensör okuma (Windows'ta CPU paket gücü için).

Windows'ta Python, CPU enerji sayacına (RAPL) doğrudan erişemez; LibreHardwareMonitor bunu kendi
sürücüsüyle okur ve http://localhost:8085/data.json adresinde JSON ağacı olarak yayınlar.
"""
import json
import re
import urllib.error
import urllib.request

from src.config import HARDWARE_MONITOR_URL

REQUEST_TIMEOUT_SECONDS = 2
_NUMBER_PATTERN = re.compile(r"-?\d+(?:[.,]\d+)?")


class HardwareMonitorError(RuntimeError):
    pass


def _parse_value(node: dict) -> float:
    raw_value = node.get("RawValue")
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    match = _NUMBER_PATTERN.search(str(raw_value if raw_value is not None else node.get("Value", "")))
    if match is None:
        raise HardwareMonitorError(f"Sensör değeri sayıya çevrilemedi: {node.get('Value')!r}")
    return float(match.group().replace(",", "."))


def _collect_sensors(node: dict, wanted: set[str], found: dict[str, float]) -> None:
    sensor_id = node.get("SensorId")
    if sensor_id in wanted:
        found[sensor_id] = _parse_value(node)
    for child in node.get("Children", ()):
        _collect_sensors(child, wanted, found)


def read_sensors(sensor_ids: tuple[str, ...]) -> dict[str, float]:
    """İstenen sensörlerin anlık değerleri. Sunucuya ulaşılamazsa ya da sensör yoksa hata fırlatır."""
    try:
        with urllib.request.urlopen(HARDWARE_MONITOR_URL, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            tree = json.load(response)
    except (urllib.error.URLError, TimeoutError) as error:
        raise HardwareMonitorError(
            f"LibreHardwareMonitor'a ulaşılamadı ({HARDWARE_MONITOR_URL}). Program yönetici olarak açık mı, "
            "Options -> Remote Web Server -> Run işaretli mi?"
        ) from error
    found: dict[str, float] = {}
    _collect_sensors(tree, set(sensor_ids), found)
    missing = set(sensor_ids) - found.keys()
    if missing:
        raise HardwareMonitorError(f"LibreHardwareMonitor'da bulunamayan sensörler: {sorted(missing)}")
    return found
