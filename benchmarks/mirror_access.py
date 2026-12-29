from common import DATA, emit
import numpy as np
def run():
    with np.load(DATA / "northern_leg.npz") as a:
        for i, side in enumerate(["low", "high"]):
            for j in (0, 1):
                s, b = a[f"p{i}{j}"]
                gap = (b - a[f"bm{i}{j}"])*1e6
                peak = np.argmax(gap)
                yield dict(side=side, sample=j, max_gap_uG=gap[peak],
                           boundary_gap_uG=gap[-1], distance_to_boundary_RJ=s[-1]-s[peak],
                           reaches_boundary=gap[peak] < 0)


if __name__ == "__main__":
    emit(__file__, run())
