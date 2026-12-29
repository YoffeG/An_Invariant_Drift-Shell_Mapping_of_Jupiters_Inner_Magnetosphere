from common import emit, rows
import numpy as np
from collections import Counter


def run():
    samples = rows("loss_cone_root_samples.csv")
    def key(p, width):
        return p["reference_condition_id"], int(float(p["west_longitude_deg"]) // width)
    counts = Counter(key(p, 10) for p in samples)
    weights = [1/counts[key(p, 10)] for p in samples]
    np.testing.assert_allclose(weights, [float(p["panel_a_weight"]) for p in samples])
    pairs = {key(p, 30) for p in samples}
    for i in range(12):
        group = [p for p in samples if key(p, 30)[1] == i]
        n = len({key(p, 30) for p in group})
        complete = [p for p in group if p["panel_c_bin_included"] == "True"]
        valid = len({key(p, 30) for p in complete})
        def hits(hemi):
            return {key(p, 30) for p in complete if p[hemi+"_loss"] == "True"}
        north, south = hits("north"), hits("south")
        yield dict(start_deg=30*i, samples=len(group), branches=n, complete=valid,
                   density_per_deg=n/(30*len(pairs)), north=len(north), south=len(south),
                   both=len(north & south), fraction_north=len(north)/valid,
                   fraction_south=len(south)/valid)


if __name__ == "__main__":
    emit(__file__, run())
