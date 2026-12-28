"""Figure 8. Loss-cone occurrence and hemispheric fractions."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_08.pdf"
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


def probability_density(edges, counts):
    widths = np.diff(np.asarray(edges, float))
    values = np.asarray(counts, float)
    if values.shape != widths.shape or np.any(widths <= 0) or np.any(values < 0):
        raise ValueError("Invalid histogram counts or edges")
    if not np.all(np.isfinite(values)) or values.sum() <= 0:
        raise ValueError("Density requires finite, nonzero loss-cone occurrence counts")
    return values / (values.sum() * widths)


def _draw_hemisphere_panel(fig, rect, hemispheres, label="(b)"):
    from matplotlib.ticker import AutoMinorLocator, MultipleLocator

    lower = fig.add_axes(rect)
    centers = np.arange(15.0, 360.0, 30.0)
    lower.bar(
        centers - 4.5,
        [v["north_fraction"] for v in hemispheres],
        width=9.0,
        color="#2878b5",
        linewidth=0,
        label="North",
    )
    lower.bar(
        centers + 4.5,
        [v["south_fraction"] for v in hemispheres],
        width=9.0,
        color="#d43d3d",
        linewidth=0,
        label="South",
    )
    lower.set(
        xlim=(0, 360),
        ylim=(0, 1.05),
        xlabel=r"System III west longitude ($^\circ$)",
        ylabel="Hemispheric fraction",
    )
    lower.xaxis.set_major_locator(MultipleLocator(90))
    lower.xaxis.set_minor_locator(MultipleLocator(30))
    lower.yaxis.set_major_locator(MultipleLocator(0.25))
    lower.yaxis.set_minor_locator(AutoMinorLocator(2))
    lower.tick_params(which="both", direction="out", top=False, right=True, labelright=False)
    lower.annotate(
        label + " North/south loss fractions",
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 5.0),
        textcoords="offset points",
        va="bottom",
    )
    lower.legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        handlelength=0.8,
        handletextpad=0.4,
        columnspacing=0.7,
        borderaxespad=0.0,
    )
    return lower


def draw_radius_density(result, destination, hemispheres=None, *, radius_coordinate="local"):
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator

    apply_paper_rcparams(plt)
    lower_bottom, lower_height = 0.50, 1.13
    gap, total_height, upper_height = 0.45, 0.72, 1.85
    total_bottom = lower_bottom + lower_height + gap
    upper_bottom = total_bottom + total_height + gap
    height = upper_bottom + upper_height + 0.25
    fig = plt.figure(figsize=(3.5, 3.3 if hemispheres is None else height))
    panel = (
        [0.16, 0.18, 0.59, 0.77]
        if hemispheres is None
        else [0.22, upper_bottom / height, 0.53, upper_height / height]
    )
    radius_panel = result.get("radius_panel", result)
    ax = fig.add_axes(panel)
    cax = fig.add_axes([0.78, panel[1], 0.025, panel[3]])
    classified = radius_panel["classified_sample_counts"].T
    ax.set_facecolor(".85")
    ax.pcolormesh(
        radius_panel["longitude_edges"],
        radius_panel["radius_edges"],
        np.ma.masked_where(classified == 0, np.ones_like(classified)),
        cmap=ListedColormap(["white"]),
        shading="flat",
        edgecolors="none",
        linewidth=0.0,
        rasterized=True,
    )
    density = np.ma.masked_where(radius_panel["density"].T <= 0, radius_panel["density"].T)
    mesh = ax.pcolormesh(
        radius_panel["longitude_edges"],
        radius_panel["radius_edges"],
        density,
        cmap="plasma",
        vmin=0.0,
        shading="flat",
        edgecolors="none",
        linewidth=0.0,
        rasterized=True,
    )
    radius_label = (
        r"$r_{\rm eq}(0)$ ($R_J$)"
        if radius_coordinate == "reference"
        else r"$r_{\rm eq}(\phi)$ ($R_J$)"
    )
    ax.set(
        xlim=(0, 360),
        ylim=(radius_panel["radius_edges"][0], radius_panel["radius_edges"][-1]),
        xlabel=r"System III west longitude ($^\circ$)",
        ylabel=radius_label,
    )
    ax.xaxis.set_major_locator(MultipleLocator(90))
    ax.xaxis.set_minor_locator(MultipleLocator(30))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.tick_params(which="both", direction="out", top=False, right=False)
    ax.tick_params(axis="y", which="both", left=True, right=True, labelleft=True, labelright=False)
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_label("Probability density", labelpad=4)
    bar.locator = MaxNLocator(nbins=4)
    bar.update_ticks()
    bar.ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    bar.ax.tick_params(
        axis="y", which="both", left=False, right=True, labelleft=False, labelright=True
    )
    contrast_colorbar_ticks(bar)
    if hemispheres is not None:
        ax.set_xlabel("")
        ax.tick_params(axis="x", which="both", labelbottom=True)
        ax.annotate(
            "(a) Loss-cone root distribution",
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0.0, 5.0),
            textcoords="offset points",
            va="bottom",
        )
        total = fig.add_axes([0.22, total_bottom / height, 0.53, total_height / height], sharex=ax)
        edges = result["longitude_edges"]
        total_density = probability_density(edges, result["longitude_counts"])
        total.stairs(total_density, edges, baseline=None, fill=False, color=".25", linewidth=1.3)
        total.set(ylim=(0, np.max(total_density) * 1.1), ylabel="Probability\ndensity")
        total.yaxis.labelpad = 1.0
        total.yaxis.set_major_locator(MaxNLocator(nbins=3))
        total.yaxis.set_minor_locator(AutoMinorLocator(2))
        total.tick_params(which="both", direction="out", top=False, right=True, labelright=False)
        total.annotate(
            "(b) Total occurrence",
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0.0, 5.0),
            textcoords="offset points",
            va="bottom",
        )
        lower = _draw_hemisphere_panel(
            fig,
            [0.22, lower_bottom / height, 0.53, lower_height / height],
            hemispheres,
            label="(c)",
        )
        # Match visible whitespace, including panel letters, ticks and legend.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        upper_box, total_box, lower_box = [p.get_tightbbox(renderer) for p in (ax, total, lower)]
        shift = (
            ((upper_box.y0 - total_box.y1) - (total_box.y0 - lower_box.y1)) / 2 / fig.bbox.height
        )
        position = total.get_position()
        total.set_position([position.x0, position.y0 + shift, position.width, position.height])
    temporary = destination.with_suffix(".tmp.pdf")
    fig.savefig(temporary)
    plt.close(fig)
    temporary.replace(destination)


def rows(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


samples = rows("loss_cone_root_samples.csv")
coverage = rows("bin_coverage.csv")
longitude = np.arange(0, 361, 10)
radius = np.unique([float(b[k]) for b in coverage for k in ("lower_RJ", "upper_RJ")])
classified = np.zeros((36, len(radius) - 1), int)
for b in coverage:
    i = int(float(b["west_deg"]) / 10)
    j = np.searchsorted(radius, float(b["lower_RJ"]))
    classified[i, j] = int(b["classified_count"])

# Each intersecting shell has unit weight per 10-degree bin.
keys = [(s["reference_condition_id"], int(float(s["west_longitude_deg"]) // 10)) for s in samples]
multiplicity = Counter(keys)
weights = [1 / multiplicity[k] for k in keys]
np.testing.assert_allclose(weights, [float(s["panel_a_weight"]) for s in samples])
counts, _, _ = np.histogram2d(
    [float(s["west_longitude_deg"]) for s in samples],
    [float(s["r_eq_RJ"]) for s in samples],
    bins=(longitude, radius),
    weights=weights,
)
density = counts / counts.sum() / (10 * np.diff(radius))
assert not np.any((counts > 0) & (classified == 0))
panel = {
    "longitude_edges": longitude,
    "radius_edges": radius,
    "density": density,
    "classified_sample_counts": classified,
}

# In each wider bin a shell counts once, but may reach both hemispheres.
totals, hemispheres = [], []
for start in range(0, 360, 30):
    group = [s for s in samples if int(s["longitude_bin_30deg_start"]) == start]
    totals.append(len({s["reference_condition_id"] for s in group}))
    complete = [s for s in group if s["panel_c_bin_included"] == "True"]
    n = len({s["reference_condition_id"] for s in complete})
    hemispheres.append(
        {
            h + "_fraction": len(
                {s["reference_condition_id"] for s in complete if s[h + "_loss"] == "True"}
            )
            / n
            for h in ("north", "south")
        }
    )
draw_radius_density(
    {"radius_panel": panel, "longitude_edges": np.arange(0, 361, 30), "longitude_counts": totals},
    OUTPUT,
    hemispheres,
)
