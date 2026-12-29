from common import DATA, emit
import numpy as np
import json
from wells import extrema, wells


def orbit(profile, event, bm, ref):
    position, field, parallel = event
    sp, edges = extrema(*profile)
    mirror = field + bm*parallel**2
    (lo, hi, action, _), = [v for v in wells(sp, edges, mirror, 96)
                            if v[0] < position < v[1]]
    if len(edges) != 5:
        raise ValueError("Expected two minima and one maximum")
    region = "both" if lo < edges[2] < hi else ("inner" if hi < edges[2] else "outer")
    return region, action/ref


def run():
    with np.load(DATA / "passages.npz") as a:
        for i, row in enumerate(json.loads(str(a["meta"]))):
            sp, e = extrema(*a[f"p{i}"])
            if len(e) != 5:
                raise ValueError("No unique saddle")
            bm, ref = row["Bm_G"], row["K_ref_RJ"]
            start, k0 = orbit(a[f"start{i}"], row.pop("start"), bm, ref)
            end, k1 = orbit(a[f"end{i}"], row.pop("end"), bm, ref)
            yield dict(**row, gap_uG=(sp(e[2])-bm)*1e6, initial=start, final=end,
                       initial_K_over_ref=k0, final_K_over_ref=k1,
                       change_from_ref_percent=100*(k1-1))


if __name__ == "__main__":
    emit(__file__, run())
