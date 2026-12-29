import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
C = 299792458.
MASS_MEV = np.array([0.51099895, 938.27208816])


def rows(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def emit(script, records):
    records = list(records)
    if not records:
        raise ValueError("No results")
    target = ROOT / "output" / (Path(script).stem + ".csv")
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(target)
    print(f"{target.name}: {len(records)} rows")
    return target
