"""Small atomically replaced CSV logs, also usable after a resumed update."""
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", newline="", encoding="utf8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
