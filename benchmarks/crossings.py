from common import DATA, emit
import numpy as np
import json
from functools import lru_cache
import JupiterMag as jm
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from tqdm import tqdm
from disk import snapshot
from wells import extrema


def disk_rotation(config):
    """System III Cartesian -> disk Cartesian, matching libcon2020::_SysIII2Mag."""
    p, t = np.deg2rad([config["xp"] - 180., config["xt"]])
    cp, sp, ct, st = np.cos(p), np.sin(p), np.cos(t), np.sin(t)
    return np.array([[ct*cp, ct*sp, st], [-sp, cp, 0.], [-st*cp, -st*sp, ct]])


@lru_cache(maxsize=1)
def model():
    jm.Internal.Config(Model="jrm33", Degree=13, CartesianIn=True, CartesianOut=True)
    with np.load(DATA / "disk.npz") as a:
        rotation = disk_rotation(json.loads(str(a["config"])))
    return rotation, snapshot()


def field(xyz):
    rotation, spline = model()
    x, y, z = rotation @ xyz
    rho = np.hypot(x, y)
    br, bp, bz = spline.evaluate(np.column_stack((rho, z))).T
    ext = rotation.T @ [(br*x-bp*y)/rho, (br*y+bp*x)/rho, bz]
    internal = jm.Internal.Field(*np.ascontiguousarray(xyz), MaxDeg=13)
    return (ext + np.asarray(internal).reshape(3, -1)) * 1.e-5


def crossing(x):
    """Map a local position north of the rotational equator to the seed meridian."""
    def tangent(t, pos):
        b = field(pos[:, None])[:, 0]
        return b / np.linalg.norm(b)

    def plane(t, pos):
        return pos[2]

    plane.terminal = True
    sol = solve_ivp(tangent, [0., .6], x, events=plane, method="DOP853",
                    rtol=2e-12, atol=2e-13, max_step=.04)
    if sol.status != 1:
        raise RuntimeError("Cannot identify equator crossing")
    x, y, _ = sol.y_events[0][0]
    return np.hypot(x, y), np.degrees(-np.arctan2(y, x)) % 360, -sol.t[-1]


def profiles(radius, west, step, tol):
    w = np.deg2rad(west)
    initial = np.array([np.cos(w), -np.sin(w), np.full_like(w, np.cos(np.pi/2))])*radius
    axes = np.array([1., 1., 0.9350100716204118])[:, None, None]
    n = len(radius)

    def rhs(s, flat):
        b = field(flat.reshape(3, -1))
        return (b / np.linalg.norm(b, axis=0)).ravel()

    def leg(sign):
        pos = initial
        ids = np.arange(n)
        count = round(.125 / step)
        if count * step != .125:
            raise ValueError('Profile step must divide the integration block')
        ts = np.linspace(0., sign*.125, count+1)
        pieces = [[] for _ in range(n)]
        for _ in range(16):
            sol = solve_ivp(rhs, (0., ts[-1]), pos.ravel(), t_eval=ts,
                            method="DOP853", rtol=tol, atol=tol/10, max_step=.04)
            if not sol.success:
                raise RuntimeError(sol.message)
            samples = sol.y.reshape(3, len(ids), -1)
            inside = np.sum((samples/axes)**2, axis=0) <= 1.
            for i, idx in enumerate(ids):
                end = np.argmax(inside[i]) if inside[i].any() else count+1
                pieces[idx].append(samples[:, i, 1:end].copy())
            keep = ~inside.any(axis=1)
            if not keep.any():
                break
            ids, pos = ids[keep], samples[:, keep, -1]
        else:
            raise RuntimeError("Incomplete atmospheric trace")
        return [np.concatenate(p, axis=1) for p in pieces]

    minus, plus = leg(-1), leg(1)
    for i in range(n):
        xyz = np.column_stack((minus[i][:, ::-1], initial[:, i], plus[i]))
        s = (np.arange(xyz.shape[1])-minus[i].shape[1])*step
        yield s, np.linalg.norm(field(xyz), axis=0)


def passage(path, t0, t1):
    # The 81-degree first mirror is south of the rotational equator.
    if path(t0)[2] < 0:
        t0 = brentq(lambda t: path(t)[2], t0, t1) + 1e-7

    def offset(t):
        r, west, s = crossing(path(t))
        _, edges = extrema(*next(profiles([r], [west], 1/512, 1e-12)))
        if len(edges) != 5:
            raise ValueError("Expected two minima and an intervening maximum")
        return s - edges[2]

    t = brentq(offset, t0, t1, xtol=1e-7)
    return crossing(path(t))[:2]


def run():
    with np.load(DATA / "passages.npz") as a:
        meta = json.loads(str(a["meta"]))
    with np.load(DATA / "tracks.npz") as tracks:
        for i, case in enumerate(tqdm(meta, desc="Well crossings")):
            path = CubicSpline(tracks[f"time_s{i}"], tracks[f"xyz_RJ{i}"])
            j = np.argmax(tracks[f"half_bounce_RJ{i}"])
            r, west = passage(path, *tracks[f"mirror_time_s{i}"][j:j+2])
            sp, e = extrema(*next(profiles([r], [west], 1/1024, 1e-13)))
            if len(e) != 5:
                raise ValueError("Two wells required")
            yield dict(species=case["species"], alpha_deg=case["alpha_deg"],
                       h_RJ=case["h_RJ"], rtol=case["rtol"], west_deg=west,
                       delta_from_archive_deg=west-case["west"],
                       gap_uG=(sp(e[2])-case["Bm_G"])*1e6)


if __name__ == "__main__":
    emit(__file__, run())
