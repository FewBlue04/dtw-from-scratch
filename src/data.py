"""Download and load UCR time-series datasets.

Data source: the UCR Time Series Classification Archive (Dau et al., 2019),
served by timeseriesclassification.com. Each dataset comes with a fixed
train/test split, and the series are already z-normalized by the archive.

Usage:
    python src/data.py          # downloads both project datasets into data/raw/
"""

import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DATASETS = ["UWaveGestureLibraryX", "ItalyPowerDemand"]
URL = "https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def download(name, retries=5):
    """Download one dataset zip and extract its TRAIN/TEST .txt files.

    The server sometimes closes the connection early on large files, so we
    retry until the zip opens cleanly.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    targets = [RAW_DIR / f"{name}_{split}.txt" for split in ("TRAIN", "TEST")]
    if all(t.exists() for t in targets):
        print(f"{name}: already downloaded")
        return

    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(URL.format(name=name), timeout=120) as resp:
                payload = resp.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                for t in targets:
                    t.write_bytes(zf.read(t.name))
            print(f"{name}: downloaded ({len(payload) / 1e6:.1f} MB zip)")
            return
        except (OSError, zipfile.BadZipFile) as err:
            print(f"{name}: attempt {attempt} failed ({err}), retrying...")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {name} after {retries} attempts")


def load(name):
    """Return X_train, y_train, X_test, y_test for a UCR dataset.

    Each .txt row is: class label, then the time-series values.
    X arrays have shape (n_series, series_length); y arrays hold int labels.
    """
    out = []
    for split in ("TRAIN", "TEST"):
        arr = np.loadtxt(RAW_DIR / f"{name}_{split}.txt")
        out += [arr[:, 1:], arr[:, 0].astype(int)]
    return tuple(out)


if __name__ == "__main__":
    for name in DATASETS:
        download(name)
        X_tr, y_tr, X_te, y_te = load(name)
        print(f"  train {X_tr.shape}, test {X_te.shape}, "
              f"classes {sorted(set(y_tr))}, "
              f"mean {X_tr.mean():.3f}, row std ~{X_tr.std(axis=1).mean():.3f}")
