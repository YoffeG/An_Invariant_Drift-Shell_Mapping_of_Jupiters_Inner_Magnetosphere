"""Figure 7. M-shell offsets and longitude-dependent radial variations."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_07.pdf"
FONT_SIZE = 8
AAS_TWO_COLUMN_WIDTH_IN = 7.1
PAPER_FIG_SIZE = (AAS_TWO_COLUMN_WIDTH_IN, 3.6)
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


def new_paper_figure(plt: Any) -> Any:
    apply_paper_rcparams(plt)
    return plt.figure(figsize=PAPER_FIG_SIZE, constrained_layout=False)


def add_panel_label(ax: Any, label: str, *, y: float = 1.025) -> None:
    ax.text(
        0.0,
        float(y),
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZE,
        clip_on=False,
    )


def rows(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def group_by_radius(records):
    groups = {}
    for row in records:
        groups.setdefault(float(row["r_seed_RJ"]), []).append(row)
    return [groups[k] for k in sorted(groups)]


def power_law(x, y):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return slope, np.exp(intercept)


fig = new_paper_figure(plt)
fig.set_size_inches(3.5, 403 / 72)
a = fig.add_axes([0.15, 0.614, 0.823, 0.35777])
b = fig.add_axes([0.15, 0.0674, 0.835, 0.45987])
for panel, label in [(a, "(a)"), (b, "(b)")]:
    add_panel_label(panel, label)
    panel.grid(False)
    panel.minorticks_on()
    panel.tick_params(which="both", right=True, top=False)

mapped = rows("mapping.csv")
with np.load(DATA / "equators.npz") as equators:
    for sample in mapped:
        xyz = equators[sample["row_id"]]
        phi = np.degrees(np.arctan2(-xyz[:, 1], xyz[:, 0]))
        r = np.linalg.norm(xyz, axis=1)
        for longitude in (0, 90, 180, 270):
            key = f"r_{longitude}_RJ"
            value = np.interp(longitude, phi, r, period=360)
            np.testing.assert_allclose(value, float(sample[key]))
            sample[key] = value
groups = group_by_radius(mapped)
flux = [np.mean([float(s["Lstar"]) for s in group]) for group in groups]
for i, longitude in enumerate((0, 90, 180, 270)):
    key = f"r_{longitude}_RJ"
    offsets = [
        np.mean([100 * (float(s[key]) / float(s["Lstar"]) - 1) for s in group]) for group in groups
    ]
    a.plot(
        flux,
        offsets,
        lw=1.6,
        color=plt.cm.plasma(0.12 + 0.24 * i),
        label=str(longitude) + r"$^\circ$",
    )
a.axhline(0, linestyle="--", color="black", linewidth=0.8, zorder=0)
a.set(
    xlabel=r"$\langle L^\ast\rangle_{\alpha}$",
    ylabel=r"$\langle [M(\phi)-L^\ast]/L^\ast\rangle_{\alpha}$ (%)",
)
a.legend(frameon=False, ncol=2, loc="lower right", columnspacing=0.8)

# Panel (b) also uses closed branches without a flux measurement.
samples = rows("rms.csv")
with np.load(DATA / "equators.npz") as equators:
    for sample in samples:
        xyz = equators[sample["row_id"]]
        phi = np.arctan2(-xyz[:, 1], xyz[:, 0]) % (2 * np.pi)
        order = np.argsort(phi)
        phi = phi[order]
        r = np.linalg.norm(xyz[order], axis=1)
        r0 = np.interp(0.0, phi, r, period=2 * np.pi)
        gaps = np.diff(np.r_[phi, phi[0] + 2 * np.pi])
        # Periodic trapezoidal quadrature accounts for local refinement.
        square = ((r - r0) / r0) ** 2
        rms = np.sqrt(np.sum(gaps * (square + np.roll(square, -1))) / (4 * np.pi))
        np.testing.assert_allclose(
            [r0, rms], [float(sample["r_zero_RJ"]), float(sample["rms_fraction"])]
        )
        sample.update(r_zero_RJ=r0, rms_fraction=rms)
groups = group_by_radius(samples)
radius = np.array([np.mean([float(s["r_zero_RJ"]) for s in g]) for g in groups])
rms = np.array([100 * np.mean([float(s["rms_fraction"]) for s in g]) for g in groups])
b.scatter(radius, rms, color=plt.cm.plasma(1.0), edgecolors="#343434", s=27, lw=0.85, zorder=3)
slope, scale = power_law(radius, rms)
x = np.geomspace(radius.min(), radius.max(), 300)
b.plot(x, scale * x**slope, color="#333333", lw=0.9, ls="--", zorder=4)
b.text(
    0.97,
    0.97,
    rf"Best fit: $[r_{{\rm eq}}(0)/R_J]^{{{slope:.2f}}}$",
    transform=b.transAxes,
    ha="right",
    va="top",
)
b.set_xlabel(r"$r_{\rm eq}(0)$ ($R_J$)", labelpad=2)
b.set_ylabel(r"$\langle\mathrm{RMS}(\frac{M(\phi)-M(0)}{M(0)})\rangle_\alpha$ (%)")
b.margins(x=0.035, y=0.09)
b.set_ylim(bottom=0)
inset = b.inset_axes([0.53, 0.49, 0.43, 0.31])
exponents = [power_law(radius[:n], rms[:n])[0] for n in range(3, len(radius) + 1)]
inset.plot(radius[2:], exponents, color="#333333", lw=0.8)
inset.set_xlabel(r"$r_{\max}$ ($R_J$)", labelpad=1)
inset.set_ylabel("Best-fit exponent", labelpad=1)
for axis in [inset.xaxis, inset.yaxis]:
    axis.set_major_locator(MaxNLocator(3))
inset.minorticks_on()
inset.margins(x=0.025, y=0.1)
inset.grid(False)
inset.tick_params(which="both", top=False, right=False, pad=2)
fig.savefig(OUTPUT)
