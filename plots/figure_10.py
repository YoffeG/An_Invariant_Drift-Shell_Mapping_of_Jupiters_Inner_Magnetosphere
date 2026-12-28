"""Figure 10. Coriolis energy thresholds."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_10.pdf"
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


def contrast_colorbar_ticks(bar):
    """Keep inward ticks legible without recoloring their labels."""
    bar.ax.tick_params(which="both", direction="in")
    bar.ax.figure.canvas.draw()
    axis = bar.ax.yaxis if bar.orientation == "vertical" else bar.ax.xaxis
    for tick in axis.get_major_ticks() + axis.get_minor_ticks():
        rgb = np.asarray(bar.cmap(bar.norm(tick.get_loc()))[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
        white_contrast = 1.05 / (luminance + 0.05)
        # White strokes remain distinct on dark/mid-tone fills at >=3:1 contrast.
        color = "white" if white_contrast >= 3.0 else "black"
        for line in (tick.tick1line, tick.tick2line):
            line.set_color(color)
            line.set_markeredgecolor(color)


def pitch_bands(records):
    """Shared display boundaries between nonoverlapping physical pitch tracks."""
    groups = sorted({r["alpha_seed"] for r in records})
    ranges = [
        (
            min(r["reference"]["alpha_eq_zero_deg"] for r in records if r["alpha_seed"] == g),
            max(r["reference"]["alpha_eq_zero_deg"] for r in records if r["alpha_seed"] == g),
        )
        for g in groups
    ]
    if any(a[1] >= b[0] for a, b in itertools.pairwise(ranges)):
        raise ValueError("Physical pitch tracks cross; a rectangular map is not valid")
    edges = [max(0.0, ranges[0][0] - 5.0)]
    edges.extend((a[1] + b[0]) / 2 for a, b in itertools.pairwise(ranges))
    edges.append(min(90.0, ranges[-1][1] + 5.0))
    return {g: (edges[i], edges[i + 1]) for i, g in enumerate(groups)}


def draw(records, destination, *, species=None, energy_label=r"$E_{\rho/R_c = 0.1}$ (MeV)"):
    """Draw the paired map or one AAS-column species variant on the same scale."""
    if species not in (None, "electron", "proton"):
        raise ValueError(f"Unknown species: {species}")
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Polygon
    from matplotlib.ticker import (
        AutoMinorLocator,
        LogFormatterMathtext,
        LogLocator,
        NullFormatter,
    )

    valid = [r for r in records if r["reference"].get("status") == "resolved"]
    energies = [
        e
        for r in valid
        for e in r["limits"].values()
        if e is not None and math.isfinite(e) and e > 0
    ]
    if not energies:
        raise ValueError("No converged curvature thresholds with physical coordinates")
    lo, hi = 10 ** math.floor(math.log10(min(energies))), 10 ** math.ceil(math.log10(max(energies)))
    hi = max(hi, lo * 10)
    norm = LogNorm(lo, hi)
    apply_paper_rcparams(plt)
    species_order = ("electron", "proton") if species is None else (species,)
    if species is None:
        fig = plt.figure(figsize=(AAS_TWO_COLUMN_WIDTH_IN, 2.9))
        axes = [fig.add_axes([x, 0.19, 0.365, 0.70]) for x in (0.085, 0.48)]
        cax = fig.add_axes([0.865, 0.19, 0.016, 0.70])
    else:
        # Match the departure figure's 3.5-inch width without scaling its fonts.
        fig = plt.figure(figsize=(3.5, 3.3))
        axes = [fig.add_axes([0.15, 0.17, 0.59, 0.75])]
        cax = fig.add_axes([0.765, 0.17, 0.025, 0.75])

    def bounds(row, key, group, fallback):
        v = row["reference"][key]
        neighbors = sorted({r["reference"][key] for r in valid if r[group] == row[group]})
        i = neighbors.index(v)
        left = (v - neighbors[i - 1]) / 2 if i else fallback / 2
        right = (neighbors[i + 1] - v) / 2 if i + 1 < len(neighbors) else fallback / 2
        # Missing rows remain gaps; do not spread one measurement across them.
        return v - min(left, fallback / 2), v + min(right, fallback / 2)

    extents = []
    bands = pitch_bands(valid)
    centers = [(r["reference"]["r_eq_zero_RJ"], r["reference"]["alpha_eq_zero_deg"]) for r in valid]
    if len(set(centers)) != len(centers):
        raise ValueError("Duplicate physical coordinates require explicit row reconciliation")
    for row, center in zip(valid, centers):
        x0, x1 = bounds(row, "r_eq_zero_RJ", "alpha_seed", 0.1)
        y0, y1 = bands[row["alpha_seed"]]
        extents.append((x0, x1))
        vertices = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for ax, particle in zip(axes, species_order):
            value = row["limits"][particle]
            if value is not None and math.isfinite(value) and value > 0:
                ax.add_patch(
                    Polygon(
                        vertices,
                        facecolor=plt.get_cmap("plasma")(norm(value)),
                        edgecolor="none",
                        linewidth=0,
                        antialiased=False,
                    )
                )
    labels = {"electron": r"e$^{-}$", "proton": r"H$^{+}$"}
    for index, (ax, particle) in enumerate(zip(axes, species_order)):
        ax.set(
            xlim=(min(v[0] for v in extents), max(v[1] for v in extents)),
            ylim=(0, 90),
            xlabel=r"$r_{\rm eq}(0)$ ($R_J$)",
        )
        label = labels[particle]
        if species is None:
            label = f"({chr(ord('a') + index)}) {label}"
        ax.text(0, 1.035, label, transform=ax.transAxes, va="bottom")
        ax.set_yticks([5, 21, 41, 61, 89])
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="both", direction="out", top=False, right=False)
        ax.grid(False, which="both")
    axes[0].set_ylabel(r"$\alpha_{\rm eq}(0)$ ($^\circ$)")
    if species is None:
        axes[1].tick_params(labelleft=False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="plasma"), cax=cax)
    cb.set_label(energy_label, labelpad=4)
    cb.locator = LogLocator(base=10, numticks=5)
    cb.formatter = LogFormatterMathtext()
    cb.update_ticks()
    # The automatic locator drops all minor ticks across wide energy ranges.
    # Include unlabeled decades skipped by the sparse major-label locator.
    cb.minorlocator = LogLocator(base=10, subs=np.arange(1, 10), numticks=100)
    cb.minorformatter = NullFormatter()
    cb.update_ticks()
    contrast_colorbar_ticks(cb)
    temporary = destination.with_suffix(".tmp.pdf")
    fig.savefig(temporary)
    plt.close(fig)
    temporary.replace(destination)


def rows(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


records = []
for row in rows("coriolis.csv"):
    records.append(
        {
            "alpha_seed": float(row["row"].split("_a")[1]),
            "reference": {
                "status": "resolved",
                "r_eq_zero_RJ": float(row["r_eq_zero_RJ"]),
                "alpha_eq_zero_deg": float(row["alpha_eq_zero_deg"]),
            },
            "limits": {s: float(row[s + "_threshold_MeV"]) for s in ("electron", "proton")},
        }
    )
draw(records, OUTPUT, energy_label=r"$E_{\mathrm{Cor}=1\%}$ (MeV)")
