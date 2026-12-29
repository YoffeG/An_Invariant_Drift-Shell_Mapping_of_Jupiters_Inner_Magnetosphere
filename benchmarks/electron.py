from common import DATA, emit
import numpy as np
from events import residuals


def run():
    b = np.loadtxt(DATA / "branch_3.csv", delimiter=",", skiprows=1)
    t = np.loadtxt(DATA / "electron.csv", delimiter=",", skiprows=1)
    x, y = b[:, 3:6], t[:, 1:4]
    yield dict(match="longitude", **residuals(x, b[:, 2], y, t[:, 4], t[:, 5]))
    nearest = np.array([np.argmin(np.linalg.norm(x-point, axis=1)) for point in y])
    dr = np.linalg.norm(y, axis=1)-np.linalg.norm(x[nearest], axis=1)
    da = np.degrees(np.arcsin(np.sqrt(t[:, 4]/t[:, 5])))-b[nearest, 2]
    yield dict(match="nearest_xyz", equator_events=len(y),
               rms_dr_RJ=np.sqrt(np.mean(dr**2)), max_dr_RJ=max(abs(dr)),
               rms_dalpha_deg=np.sqrt(np.mean(da**2)), max_dalpha_deg=max(abs(da)))


if __name__ == "__main__":
    emit(__file__, run())
