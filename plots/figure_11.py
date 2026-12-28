"""Figure 11. Drift-shell splitting on the 9 RJ reference field line."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_11.pdf"
FONT_SIZE = 8
AAS_TWO_COLUMN_WIDTH_IN = 7.1
PAPER_FONT = "Nimbus Mono PS"
PAPER_MAJOR_TICK = {"direction": "in", "width": 0.55, "length": 3}
PAPER_MINOR_TICK = {"direction": "in", "width": 0.45, "length": 1.7}


def apply_paper_rcparams(plt: Any) -> None:
    from matplotlib import font_manager

    for font_path in sorted((Path(__file__).parent / "assets/fonts").glob("NimbusMonoPS-*.otf")):
        font_manager.fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": "monospace",
            "font.monospace": [PAPER_FONT],
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "figure.titlesize": FONT_SIZE,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": PAPER_MAJOR_TICK["length"],
            "ytick.major.size": PAPER_MAJOR_TICK["length"],
            "xtick.major.width": PAPER_MAJOR_TICK["width"],
            "ytick.major.width": PAPER_MAJOR_TICK["width"],
            "xtick.minor.size": PAPER_MINOR_TICK["length"],
            "ytick.minor.size": PAPER_MINOR_TICK["length"],
            "xtick.minor.width": PAPER_MINOR_TICK["width"],
            "ytick.minor.width": PAPER_MINOR_TICK["width"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Nimbus Mono PS",
            "mathtext.it": "Nimbus Mono PS:italic",
            "mathtext.bf": "Nimbus Mono PS:bold",
            "mathtext.cal": "Nimbus Mono PS",
            "mathtext.sf": "Nimbus Mono PS",
            "mathtext.tt": "Nimbus Mono PS",
        }
    )


def radius(xyz, longitude):
    west = np.degrees(np.arctan2(-xyz[:, 1], xyz[:, 0]))
    return np.interp(longitude, west, np.linalg.norm(xyz, axis=1), period=360)


longitude = np.arange(361)
with np.load(DATA / "equators.npz") as equators:
    delta = radius(equators["r9_a21"], longitude) - radius(equators["r9_a71"], longitude)
apply_paper_rcparams(plt)
fig = plt.figure(figsize=(3.5, 2.65))
ax = fig.add_axes([0.20, 0.19, 0.76, 0.77])
ax.axhline(0, color=".4", ls="--", lw=0.65)
ax.plot(longitude, delta, color="black", lw=1.1)
ax.set(
    xlim=(0, 360),
    xticks=[0, 90, 180, 270, 360],
    xlabel=r"System III west longitude ($^\circ$)",
    ylabel=r"$r_{\rm eq,21^\circ}-r_{\rm eq,71^\circ}$ ($R_J$)",
)
ax.minorticks_on()
ax.tick_params(which="both", right=True, top=False)
ax.grid(False)
fig.savefig(OUTPUT)
