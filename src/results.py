"""Koşum sonuçlarının CSV'ye eklenmesi ve hangi koşumların bittiğinin okunması."""
import csv
from pathlib import Path


def append_run(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)


def completed_run_keys(path: Path) -> set[tuple[str, float, int]]:
    if not path.exists():
        return set()
    with open(path, newline="") as file:
        return {(row["model"], float(row["fraction"]), int(row["seed"])) for row in csv.DictReader(file)}
