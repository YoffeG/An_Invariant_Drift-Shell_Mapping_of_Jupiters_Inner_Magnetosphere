from common import DATA, emit, rows
import numpy as np
def run():
    with np.load(DATA / "cones.npz") as cones:
        for row in rows("conditions.csv"):
            name = row["row"]
            north, south, ok = cones[name].T
            alpha = float(row["alpha_deg"])
            valid = (ok > 0) & np.isfinite(north) & np.isfinite(south)
            hits = np.maximum(north, south) >= alpha
            status = "loss" if any(hits & valid) else ("trapped" if valid.all() else "unknown")
            branch = "trapped" if row["invariant"] == "DIRECT_CERTIFIED" else "loss"
            yield dict(row=name, branch=branch, M=status, valid=valid.sum(),
                       disagree="" if status == "unknown" else int(branch != status),
                       in_map=row["plotted"], flagged_in_map=row["comparison"])


if __name__ == "__main__":
    emit(__file__, run())
