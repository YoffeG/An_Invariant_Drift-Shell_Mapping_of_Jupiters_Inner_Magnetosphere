"""Piecewise quintic interpolation of the axisymmetric CON2020 flux."""
import json
import numpy as np
from scipy.interpolate import BSpline, RectBivariateSpline, make_interp_spline
from common import DATA


class DiskSpline:
    """Piecewise quintic tensor splines with common edge values and no gaps."""
    def __init__(self, rho, z, field, config):
        self.rho, self.z = np.asarray(rho), np.asarray(z)
        values = np.asarray(field).copy()
        if (len(self.rho) < 6 or len(self.z) < 6
                or np.any(np.diff(self.rho) <= 0) or np.any(np.diff(self.z) <= 0)
                or values.shape != (len(rho), len(z), 3)
                or not np.all(np.isfinite(values)) or self.rho[0] <= 0):
            raise ValueError("Invalid integral field grid")
        # Tabulating rho*B_phi removes its native 1/rho factor, not its physics.
        values[:, :, 1] *= self.rho[:, None]
        self.r_edges = [rho[0]] + [v for v in (config["r0"], config["r1"])
                                   if rho[0] < v < rho[-1]] + [rho[-1]]
        self.z_edges = [z[0]] + [v for v in (-config["d"], config["d"])
                                 if z[0] < v < z[-1]] + [z[-1]]
        self.patches = {}
        for i, (lo, hi) in enumerate(zip(self.r_edges[:-1], self.r_edges[1:])):
            ri = np.flatnonzero((self.rho >= lo) & (self.rho <= hi))
            for j, (bottom, top) in enumerate(zip(self.z_edges[:-1], self.z_edges[1:])):
                zi = np.flatnonzero((self.z >= bottom) & (self.z <= top))
                if min(len(ri), len(zi)) < 6:
                    raise ValueError("Each physical disk region requires six knots per axis")
                self.patches[i, j] = [RectBivariateSpline(self.rho[ri], self.z[zi],
                    values[np.ix_(ri, zi, [k])][:, :, 0], kx=5, ky=5, s=0)
                    for k in range(3)]

    def contains(self, rho, z):
        return self.rho[0] <= rho <= self.rho[-1] and self.z[0] <= z <= self.z[-1]

    def evaluate(self, points, dr=0, dz=0):
        p = np.asarray(points, dtype=float).reshape(-1, 2)
        if (not np.all(np.isfinite(p)) or np.any(p[:, 0] < self.rho[0])
                or np.any(p[:, 0] > self.rho[-1]) or np.any(p[:, 1] < self.z[0])
                or np.any(p[:, 1] > self.z[-1])):
            raise ValueError("Field-cache extrapolation is forbidden")
        ii = np.clip(np.searchsorted(self.r_edges, p[:, 0], side="right")-1,
                     0, len(self.r_edges)-2)
        jj = np.clip(np.searchsorted(self.z_edges, p[:, 1], side="right")-1,
                     0, len(self.z_edges)-2)
        result = np.empty((len(p), 3))
        if dr not in (0, 1) or dz not in (0, 1):
            raise ValueError("Only field values and first derivatives are supported")
        for key in set(zip(ii, jj)):
            mask = (ii == key[0]) & (jj == key[1])
            for k, spline in enumerate(self.patches[key]):
                result[mask, k] = spline.ev(p[mask, 0], p[mask, 1], dx=dr, dy=dz)
                if k == 1:
                    result[mask, k] /= p[mask, 0]
                    if dr:
                        result[mask, k] -= spline.ev(p[mask, 0], p[mask, 1], dy=dz)/p[mask, 0]**2
        return result



class FluxSpline(DiskSpline):
    def __init__(self, rho, z, field, config):
        super().__init__(rho, z, field, config)
        self.flux = {}
        self.left = {}
        field = np.asarray(field)
        for j, (bottom, top) in enumerate(zip(self.z_edges[:-1], self.z_edges[1:])):
            zi = np.flatnonzero((self.z >= bottom) & (self.z <= top))
            self.left[j] = make_interp_spline(self.z[zi], self.rho[0]*field[0, zi, 0], k=5)
            prefix = None
            for i, (lo, hi) in enumerate(zip(self.r_edges[:-1], self.r_edges[1:])):
                ri = np.flatnonzero((self.rho >= lo) & (self.rho <= hi))
                weighted = self.rho[ri, None]*field[np.ix_(ri, zi, [2])][:, :, 0]
                spline = RectBivariateSpline(self.rho[ri], self.z[zi], weighted, kx=5, ky=5, s=0)
                tx, ty, coefficients = spline.tck
                nr, nz = len(tx)-6, len(ty)-6
                primitive = BSpline(tx, coefficients.reshape(nr, nz), 5, axis=0).antiderivative()
                offset = primitive(lo)
                if prefix is None:
                    prefix = np.zeros(nz)
                basis = BSpline(ty, np.eye(nz), 5, axis=0)
                self.flux[i, j] = (spline, primitive, prefix-offset, basis)
                prefix = prefix + primitive(hi)-offset

    def evaluate(self, points, dr=0, dz=0):
        if (dr, dz) not in ((0, 0), (1, 0), (0, 1)):
            raise ValueError('Only field values and first derivatives are supported')
        p = np.asarray(points, dtype=float).reshape(-1, 2)
        # The parent validates the domain and supplies the unchanged B_phi fit.
        result = super().evaluate(p, dr=dr, dz=dz)
        ii = np.clip(np.searchsorted(self.r_edges, p[:, 0], side='right')-1, 0, len(self.r_edges)-2)
        jj = np.clip(np.searchsorted(self.z_edges, p[:, 1], side='right')-1, 0, len(self.z_edges)-2)
        for i, j in set(zip(ii, jj)):
            mask = (ii == i) & (jj == j)
            r, z = p[mask].T
            spline, primitive, offset, basis = self.flux[i, j]
            integrated = primitive(r)+offset
            br = (self.left[j](z, nu=dz)-np.einsum('ij,ij->i', integrated, basis(z, nu=dz+1)))/r
            bz = spline.ev(r, z, dy=dz)/r
            if dr:
                result[mask, 0] = -spline.ev(r, z, dy=1)/r-br/r
                result[mask, 2] = spline.ev(r, z, dx=1)/r-bz/r
            else:
                result[mask, 0], result[mask, 2] = br, bz
        return result



def snapshot():
    with np.load(DATA / 'disk.npz') as a:
        return FluxSpline(a['rho'], a['z'], a['field'], json.loads(str(a['config'])))
