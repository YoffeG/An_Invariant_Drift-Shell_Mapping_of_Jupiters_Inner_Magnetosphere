from common import emit, rows
import numpy as np
from itertools import groupby


def run():
    key = lambda p: p["row"]
    for name, group in groupby(sorted(rows("midpoints.csv"), key=key), key):
        checks = list(group)
        b, k, height = [np.array([float(p[c]) for p in checks])
                        for c in ("F1", "F2", "minimum_mirror_clearance_RJ")]
        accepted = (abs(b) <= 1e-6) & (abs(k) <= 1e-6)
        mirrors = [p["minus"] == p["plus"] == "mirror_found" for p in checks]
        yield dict(row=name, samples=len(checks), recovered=accepted.sum(),
                   trapped=(accepted & mirrors & (height > 0)).sum(),
                   max_abs_log_B=max(abs(b)), max_abs_log_K=max(abs(k)),
                   min_mirror_clearance_RJ=min(height))


if __name__ == "__main__":
    emit(__file__, run())
