from common import DATA, emit
import numpy as np
from tqdm import tqdm


def archived_field():
    """Historical atlas coordinates were passed directly to both field models."""
    import JupiterMag as jm
    jm.Internal.Config(Model="jrm33", Degree=13, CartesianIn=True, CartesianOut=True)
    jm.Con2020.Config(equation_type="analytic", CartesianIn=True, CartesianOut=True)

    def field(xyz):
        xyz = np.ascontiguousarray(xyz.T)
        b = np.array(jm.Internal.Field(*xyz, MaxDeg=13))
        b += jm.Con2020.Field(*xyz)
        return b.T * 1.e-5  # nT to G
    return field


def cap_flux(xyz, field, north, n_theta=64):
    """Vectorized archived _ring_flux: midpoint strips and trapezoidal colatitudes."""
    phi = np.mod(np.arctan2(-xyz[:, 1], xyz[:, 0]), 2*np.pi)
    order = np.argsort(phi)
    theta = np.arccos(xyz[order, 2])
    boundary = .5*(theta + np.roll(theta, -1))
    edge = np.r_[phi[order], phi[order[0]] + 2*np.pi]
    mid = .5*(edge[:-1] + edge[1:])
    lo, hi = (np.zeros_like(theta), boundary) if north else (boundary, np.full_like(theta, np.pi))
    th = np.linspace(lo, hi, n_theta, axis=1)
    st = np.sin(th)
    vectors = np.stack((st*np.cos(mid[:, None]), -st*np.sin(mid[:, None]), np.cos(th)), axis=-1)
    br = np.sum(field(vectors.reshape(-1, 3)).reshape(vectors.shape)*vectors, axis=2)
    return float(np.dot(np.diff(edge), np.trapezoid(br*st, th, axis=1)))


def run():
    field = archived_field()
    with np.load(DATA / "footprints.npz") as a:
        for key in tqdm(a.files, desc="Polar caps"):
            north, south = a[key]
            record = dict(row=key)
            for stride, tag in [(1, "half"), (2, "one")]:
                n = cap_flux(north[::stride], field, True)
                s = cap_flux(south[::stride], field, False)
                l = 2*np.pi*4.280 / np.abs([n, s])
                record[tag+"_north"] = l[0]
                record[tag+"_south"] = l[1]
                record[tag+"_mean"] = l.mean()
            record["change_percent"] = 100*(record["one_mean"]/record["half_mean"]-1)
            yield record


if __name__ == "__main__":
    emit(__file__, run())
