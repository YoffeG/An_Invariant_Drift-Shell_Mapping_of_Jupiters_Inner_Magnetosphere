from common import DATA, emit
import numpy as np
from disk import snapshot
from tqdm import tqdm


def run():
    model = snapshot()
    fraction = (1 - 1/np.sqrt(3))/2
    x, z = [a[:-1] + fraction*np.diff(a) for a in (model.rho, model.z)]
    points = np.array(np.meshgrid(x, z, indexing="ij")).reshape(2, -1).T
    with np.load(DATA / "direct.npz") as a:
        native, total = a["field"], a["minimum_total"]
    if len(points) != len(native):
        raise ValueError("Incompatible sampling grid")
    error = np.empty(len(points))
    for i in tqdm(range(0, len(points), 2048), desc="Field batches"):
        j = slice(i, i+2048)
        error[j] = np.linalg.norm(model.evaluate(points[j])-native[j], axis=1)
    exterior = np.linalg.norm(points, axis=1) >= 1
    yield dict(points=len(points), median_uG=10*np.median(error),
               p99_uG=10*np.percentile(error, 99), max_uG=10*error.max(),
               exterior_count=exterior.sum(),
               max_relative_exterior=(error[exterior]/total[exterior]).max())


if __name__ == "__main__":
    emit(__file__, run())
