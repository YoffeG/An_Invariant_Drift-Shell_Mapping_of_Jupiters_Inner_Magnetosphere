from common import DATA, emit
import numpy as np
from common import C, MASS_MEV


def run():
    with np.load(DATA / "curvature.npz") as a:
        for key in a.files:
            coeff = a[key]
            if not np.all(np.isfinite(coeff)) or max(coeff) <= 0:
                raise ValueError(key)
            # Geometry coefficients multiply rigidity in T m; |q| = e.
            pc = 0.1*C*1e-6/max(coeff)
            energy = np.hypot(MASS_MEV, pc)-MASS_MEV
            yield dict(row=key, nodes=len(coeff), pc_MeV=pc,
                       electron_MeV=energy[0], proton_MeV=energy[1])


if __name__ == "__main__":
    emit(__file__, run())
