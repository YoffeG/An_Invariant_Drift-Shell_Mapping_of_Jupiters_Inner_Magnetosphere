import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq
from scipy.special import roots_legendre


def extrema(s, b):
    spline = make_interp_spline(s, b, k=5)
    deriv = spline.derivative()
    slopes = deriv(s)
    turns = [brentq(deriv, s[i], s[i+1], xtol=1e-13)
             for i in np.flatnonzero(np.signbit(slopes[1:]) != np.signbit(slopes[:-1]))]
    return spline, np.r_[s[0], turns, s[-1]]


def wells(spline, edges, bm, order=64):
    d = spline(edges) / bm - 1
    if np.any(np.abs(d) < 1.e-13):
        raise ValueError("Mirror tangency or endpoint requires a one-sided limit")
    roots = [brentq(lambda t: float(spline(t))-bm, edges[i], edges[i+1], xtol=1e-14)
             for i in np.flatnonzero(d[1:]*d[:-1] < 0)]
    x, w = roots_legendre(order)
    result = []
    for a, b in zip(roots, roots[1:]):
        if spline((a+b)/2) >= bm:
            continue
        turns = edges[(a < edges) & (edges < b)]
        nodes = np.r_[a, turns, b]
        mid, half = (nodes[:-1]+nodes[1:])/2, np.diff(nodes)/2
        t = np.pi*x/2
        q = mid[:, None] + half[:, None]*np.sin(t)
        u = 1 - spline(q)/bm
        if np.min(u) <= 0:
            raise ValueError("Unresolved mirror endpoint")
        action = (np.pi/2)*half @ (np.sqrt(u) @ (w*np.cos(t)))
        result.append((a, b, float(action), np.min(spline(turns))))
    return result
