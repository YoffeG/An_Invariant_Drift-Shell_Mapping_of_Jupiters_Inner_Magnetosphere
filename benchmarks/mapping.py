from common import DATA, emit, rows
import numpy as np
from collections import defaultdict


def run():
    groups = defaultdict(list)
    flux = {p["row_id"]: float(p["Lstar"]) for p in rows("mapping.csv")}
    with np.load(DATA / "equators.npz") as a:
        for row in rows("rms.csv"):
            key = row["row_id"]
            xyz = a[key]
            phi = np.arctan2(-xyz[:, 1], xyz[:, 0]) % (2*np.pi)
            order = np.argsort(phi)
            phi = phi[order]
            r = np.linalg.norm(xyz[order], axis=1)
            selected = np.interp(np.arange(4)*np.pi/2, phi, r, period=2*np.pi)
            r0 = selected[0]
            square = (r/r0-1)**2
            gaps = np.diff(np.r_[phi, phi[0]+2*np.pi])
            rms = np.sqrt(np.dot(gaps, square+np.roll(square, -1))/(4*np.pi))
            np.testing.assert_allclose([r0, rms],
                                       [float(row["r_zero_RJ"]), float(row["rms_fraction"])])
            groups[float(row["r_seed_RJ"])].append((r0, rms, flux.get(key), selected))
    x, y = [], []
    for radius, items in sorted(groups.items()):
        x.append(np.mean([t[0] for t in items]))
        y.append(np.mean([100*t[1] for t in items]))
        valid = [(l, m) for _, _, l, m in items if l is not None]
        offset = np.mean([100*(m/l-1) for l, m in valid], axis=0) if valid else [""]*4
        yield dict(seed_RJ=radius, shells=len(items), with_flux=len(valid),
                   r_eq_zero_RJ=x[-1], mean_rms_percent=y[-1],
                   fit_through_radius=np.polyfit(np.log(x), np.log(y), 1)[0] if len(x)>=3 else "",
                   **{f"offset_{90*i}_percent": z for i, z in enumerate(offset)})


if __name__ == "__main__":
    emit(__file__, run())
