"""Optional direct integral check on the reference and crossing field lines."""
import json
import numpy as np
import JupiterMag as jm
from scipy.integrate import solve_ivp
from tqdm import tqdm
from common import DATA, emit, rows
from wells import extrema


def native(xyz):
    """Bypass the spline without changing the archived coordinate convention."""
    pos = np.ascontiguousarray(xyz)
    internal = np.asarray(jm.Internal.Field(*pos, MaxDeg=13))
    external = np.asarray(jm.Con2020.Field(*pos))
    return (internal + external).reshape(3, -1) * 1.e-5


def evaluate(model, r, west, centers, step, tol, spacing):
    w = np.deg2rad(west)
    start = r*np.array([np.cos(w), -np.sin(w), 0.])

    def tangent(s, xyz):
        b = model(xyz[:, None])[:, 0]
        return b / np.linalg.norm(b)

    # Locate each extremum independently on the retraced line. Evaluate B
    # again at that position, not from the local polynomial's amplitude.
    samples = centers[:, None] + np.arange(-4, 5) * spacing
    sol = solve_ivp(tangent, (0., samples.min()), start, method="DOP853",
                    rtol=tol, atol=tol/10, first_step=step, max_step=step,
                    dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    mag = np.linalg.norm(model(sol.sol(samples.ravel())), axis=0).reshape(samples.shape)
    turns = []
    for j, (s, b) in enumerate(zip(samples, mag)):
        sp, edges = extrema(s, b)
        if len(edges) != 3 or (-1)**j * sp(edges[1], 2) <= 0:
            raise ValueError("Extremum not recovered on the retraced line")
        turns.append(edges[1])
    xyz = sol.sol(turns)
    return xyz, np.linalg.norm(model(xyz), axis=0)



def run():
    jm.Internal.Config(Model="jrm33", Degree=13, CartesianIn=True, CartesianOut=True)
    jm.Con2020.Config(equation_type="integral", CartesianIn=True, CartesianOut=True)
    with np.load(DATA / "passages.npz") as p:
        centers = {float(d["west"]): extrema(*p[f"p{i}"])[1][1:-1]
                   for i, d in enumerate(json.loads(str(p["meta"])))}
    centers[0.] = np.array([-0.1536382345456])
    reference = {}
    for d in tqdm(rows("local_field.csv"), desc="Direct field lines"):
        w, tol = float(d["west_deg"]), float(d["rtol"])
        _, b = evaluate(native, float(d["r0"]), w, centers[w],
                        float(d["max_step_RJ"]), tol, float(d["spacing_RJ"]))
        if w == 0:
            reference[tol] = b[0]
            continue
        bm = reference[tol]/np.sin(np.deg2rad(float(d["angle_deg"])))**2
        yield dict(west_deg=w, rtol=tol, direct_gap_uG=(b[1]-bm)*1e6,
                   peak_change_uG=(b[1]-float(d["native_G"]))*1e6)


if __name__ == "__main__":
    emit(__file__, run())
