from common import DATA, emit
import numpy as np
import json
from scipy.optimize import brentq


def run():
    data = json.loads((DATA / "impacts.json").read_text())
    axes = np.array([data["surface"][k] for k in ("a_RJ", "a_RJ", "c_RJ")])
    for case in data["brackets"]:
        before, after = case["before"], case["after"]
        x, y = [np.array(t["xyz_RJ"]) for t in (before, after)]
        def level(u):
            return np.linalg.norm((x + u*(y-x))/axes)-1
        if not case["adjacent_saved_samples"] or not level(0) > 0 >= level(1):
            raise ValueError("Not an inward crossing")
        u = brentq(level, 0, 1)
        p = x + u*(y-x)
        yield dict(species=case["species"], phase=case["phase"],
                   t0_s=before["time_s"], t1_s=after["time_s"],
                   west_deg=np.degrees(np.arctan2(-p[1], p[0])) % 360,
                   latitude_deg=np.degrees(np.arcsin(p[2]/np.linalg.norm(p))))


if __name__ == "__main__":
    emit(__file__, run())
