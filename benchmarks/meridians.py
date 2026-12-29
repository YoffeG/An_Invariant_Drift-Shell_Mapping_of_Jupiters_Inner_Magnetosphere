from common import DATA, emit, rows
import numpy as np
from itertools import product


def scale(d):
    d = abs(d)
    median = np.median(d, axis=0)
    mad = np.median(abs(d-median), axis=0)
    robust = np.maximum(np.percentile(d, 95, axis=0), median + 3*1.4826*mad)
    return np.maximum(8*robust, [5e-4, 1e-3])


def solve(order, longitude, x, guess, residual, rank, step, curvature):
    single = 0.05*residual/1e-3 + 0.02*np.max(abs(x-guess)/step, axis=1) + 1e-8*rank

    def cost(a, b, c):
        # Charge the middle point once, including its incoming step.
        w = ((longitude[b]-longitude[a]) % 360)/((longitude[c]-longitude[a]) % 360)
        error = x[b] - ((1-w)*x[a]+w*x[c])
        return single[b] + max(abs(x[b]-x[a])/step) + max(abs(error)/curvature)

    best = (np.inf, ())
    # The last two indices are sufficient to price the next candidate.
    for first, second in product(*order[:2]):
        states = {(first, second): (0., (first, second))}
        for candidates in order[2:]:
            new = {}
            for (a, b), (total, path) in states.items():
                for c in candidates:
                    option = (total+cost(a, b, c), path+(c,))
                    new[b, c] = min(new.get((b, c), (np.inf, ())), option)
            states = new
        for (a, b), (total, path) in states.items():
            total += cost(a, b, first) + cost(b, first, second)
            best = min(best, (total, path))
    return best


def run():
    p = rows("candidates.csv")
    def column(name):
        return np.array([float(v[name]) for v in p])
    lon = column("west_deg")
    x = np.column_stack((column("r_eq"), column("alpha")))
    guess = np.column_stack((column("r_predictor_eq"), column("alpha_predictor")))
    residual = np.maximum(abs(column("F1")), abs(column("F2")))
    rank = np.array([{"trace_primary": 0, "table": 1}.get(v["family"], 2) for v in p])
    pools = {}
    for i, v in enumerate(p):
        if residual[i] > 1e-6:
            continue
        key = round(float(v["r0"]), 10), round(x[i, 1], 8)
        group = pools.setdefault(lon[i], {})
        if key not in group or residual[i] < residual[group[key]]:
            group[key] = i
    nodes = np.array(sorted(pools))
    groups = [list(pools[t].values()) for t in nodes]
    seed = guess[[min(g, key=lambda i: rank[i]) for g in groups]]
    dx = np.roll(seed, -1, axis=0)-seed
    step, curvature = scale(dx), scale(dx-np.roll(dx, 1, axis=0))
    reference = np.loadtxt(DATA / "branch_2.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(nodes, reference[:, 0], atol=1e-9)
    for origin in [0, 60, 90, 119, 180, 270]:
        j = np.argmin(abs(nodes-origin))
        np.testing.assert_allclose(nodes[j], origin, atol=1e-9)
        objective, path = solve(groups[j:]+groups[:j], lon, x, guess, residual, rank,
                                step, curvature)
        chosen = np.roll(path, j)
        if not origin:
            base = chosen
        matches = (np.abs(column("r0")[chosen]-reference[:, 1]) < 1e-10)
        matches &= np.abs(x[chosen, 1]-reference[:, 2]) < 1e-8
        yield dict(start_deg=origin, roots=len(chosen), candidates=sum(map(len, groups)),
                   different_from_zero=np.sum(chosen != base),
                   different_from_figure=np.sum(~matches), objective=objective,
                   step_RJ=step[0], step_deg=step[1], curvature_RJ=curvature[0],
                   curvature_deg=curvature[1])


if __name__ == "__main__":
    emit(__file__, run())
