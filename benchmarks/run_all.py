"""Write the numerical tables and check against the packaged results."""
import argparse
import csv
import importlib
import math

from common import ROOT, emit

STUDIES = (
    "meridians", "midpoints", "flux_spacing", "electron", "protons",
    "interception", "mirror_access", "bounce_resolution", "crossings",
    "local_field", "field_accuracy", "field_derivatives", "curvature",
    "coriolis", "mshell", "mapping", "loss_counts", "shell_splitting",
)


def matches(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-7)
    except ValueError:
        return False


def compare(path):
    with path.open() as f, (ROOT / "reference" / path.name).open() as ref:
        for i, (actual, expected) in enumerate(zip(csv.reader(f), csv.reader(ref), strict=True), 1):
            for j, (x, y) in enumerate(zip(actual, expected, strict=True), 1):
                if not matches(x, y):
                    raise ValueError(f"{path.name}:{i}:{j}: expected {y}, got {x}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Repeat the native field-line integrations")
    args = parser.parse_args()
    modules = STUDIES + (("retrace",) if args.direct else ())
    for name in modules:
        m = importlib.import_module(name)
        compare(emit(m.__file__, m.run()))
    print(f"Verified {len(modules)} numerical tables.")


if __name__ == "__main__":
    main()
