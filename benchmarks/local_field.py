from common import emit, rows
import numpy as np
def run():
    records = rows("local_field.csv")
    for p in records:
        if p["track"] == "reference":
            continue
        ref, = [q for q in records if q["track"] == "reference" and q["rtol"] == p["rtol"]]
        factor = np.sin(np.deg2rad(float(p["angle_deg"])))**2
        gap = {m: (float(p[m+"_G"])-float(ref[m+"_G"])/factor)*1e6
               for m in ("cached", "native")}
        yield dict(species=p["track"].split("_")[0], alpha_deg=p["angle_deg"],
                   west_deg=p["west_deg"], step_RJ=p["max_step_RJ"], rtol=p["rtol"],
                   cached_gap_uG=gap["cached"], direct_gap_uG=gap["native"],
                   difference_uG=gap["cached"]-gap["native"],
                   connected=gap["native"] < 0, max_vector_error_uG=p["max_vector_error_uG"])


if __name__ == "__main__":
    emit(__file__, run())
