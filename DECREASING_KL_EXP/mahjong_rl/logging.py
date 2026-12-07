"""Small atomically replaced CSV logs, also usable after a resumed update."""
import csv
import os
import time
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
        # A Windows reader (a progress monitor, Excel) can briefly hold the destination without
        # delete-sharing. Retry, then skip: each call rewrites the full history, so the next one catches up.
        for attempt in range(30):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32):
                    raise
                if attempt == 29:
                    print(f"Warning: {path} is locked by another program; skipped this write.", flush=True)
                    break
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)
