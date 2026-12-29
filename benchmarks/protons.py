from common import DATA, emit
import numpy as np
from events import residuals


def run():
    with np.load(DATA / "protons.npz") as a:
        for name in a.files:
            if name.count("_") != 3:
                continue
            key, start, span = name.rsplit("_", 2)
            b, t = a[key], a[name]
            yield dict(row=key, start_deg=start, span_deg=span,
                       **residuals(b[:, :3], b[:, 3], t[:, :3], t[:, 3], t[:, 4]))


if __name__ == "__main__":
    emit(__file__, run())
