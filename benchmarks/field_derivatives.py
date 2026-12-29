from common import DATA, emit
import numpy as np
from disk import snapshot


def run():
    model = snapshot()
    with np.load(DATA / "stencils.npz") as a:
        for j, coordinate in enumerate(["rho", "z"]):
            h = a[f"h{j}"][:, None]
            plus, minus, plus2, minus2 = a[f"fields{j}"]
            # Fourth-order Richardson estimate from centered native fields.
            direct = (4*(plus2-minus2)/h - (plus-minus)/(2*h))/3
            gradient = model.evaluate(a["points"], dr=1-j, dz=j)
            error = 10*np.linalg.norm(gradient-direct, axis=1)
            yield dict(axis=coordinate, points=len(h), max_uG_per_RJ=error.max(),
                       median_uG_per_RJ=np.median(error))


if __name__ == "__main__":
    emit(__file__, run())
