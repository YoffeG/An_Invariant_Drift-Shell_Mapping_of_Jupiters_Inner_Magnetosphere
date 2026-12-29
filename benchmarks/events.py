import numpy as np


def residuals(reference_xyz, reference_alpha, sample_xyz, sample_B, bm):
    """Compare at physical west longitude, without fitting particles to the branch."""
    longitude = np.mod(-np.arctan2(reference_xyz[:, 1], reference_xyz[:, 0]), 2*np.pi)
    # Both arrays are ordered by seed longitude, which must map one-to-one.
    if np.any(np.diff(np.unwrap(longitude)) <= 0):
        raise ValueError('Magnetic-equator longitude is not one-to-one')
    query = np.mod(-np.arctan2(sample_xyz[:, 1], sample_xyz[:, 0]), 2*np.pi)
    radius = np.linalg.norm(reference_xyz, axis=1)
    expected_r = np.interp(query, longitude, radius, period=2*np.pi)
    expected_a = np.interp(query, longitude, reference_alpha, period=2*np.pi)
    ratio = sample_B / bm
    if not np.all(np.isfinite(ratio) & (ratio > 0) & (ratio <= 1)):
        raise ValueError('Invalid pitch-angle domain at a measured equator event')
    alpha = np.degrees(np.arcsin(np.sqrt(ratio)))
    dr = np.linalg.norm(sample_xyz, axis=1) - expected_r
    da = alpha - expected_a
    if len(dr) < 3 or not np.all(np.isfinite(dr)) or not np.all(np.isfinite(da)):
        raise ValueError('Insufficient finite magnetic-equator events')
    return dict(equator_events=len(dr), rms_dr_RJ=float(np.sqrt(np.mean(dr**2))),
                max_dr_RJ=float(np.max(np.abs(dr))),
                rms_dalpha_deg=float(np.sqrt(np.mean(da**2))),
                max_dalpha_deg=float(np.max(np.abs(da))))
