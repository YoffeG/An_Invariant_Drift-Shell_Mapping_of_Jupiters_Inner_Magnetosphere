from common import DATA, emit
import numpy as np
def run():
    west = np.arange(360)
    with np.load(DATA / "equators.npz") as a:
        x, y = a["r9_a21"], a["r9_a71"]
    def radius(points):
        phi = np.degrees(np.arctan2(-points[:, 1], points[:, 0]))
        return np.interp(west, phi, np.linalg.norm(points, axis=1), period=360)
    diff = radius(x)-radius(y)
    j = np.argmax(abs(diff))
    yield dict(initial_separation_m=np.linalg.norm(x[0]-y[0])*71492000,
               west_deg=west[j], delta_RJ=diff[j], delta_km=diff[j]*71492)


if __name__ == "__main__":
    emit(__file__, run())
