"""Figure 6. Branch classification and flux contours."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_06.pdf"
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


def style_paper_figure(fig: Any) -> None:
    """Apply the root-context typography and ticks, including helper-drawn text."""
    from matplotlib.text import Text

    fig.set_size_inches(PAPER_FIG_SIZE)
    for ax in fig.axes:
        ax.tick_params(which="major", labelsize=FONT_SIZE, **PAPER_MAJOR_TICK)
        ax.tick_params(which="minor", labelsize=FONT_SIZE, **PAPER_MINOR_TICK)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
    for text in fig.findobj(match=Text):
        text.set_fontfamily(PAPER_FONT)
        text.set_fontsize(FONT_SIZE)
        text.set_fontweight("normal")


COLORS = {
    "closed": "#239447",
    "loss_cone": "#d14949",
    "loss_cone_non_smooth": "#8c56a8",
    "unresolved": "#777777",
}
CELL_EDGE_COLOR = "#c3c3c3"
CELL_EDGE_WIDTH = 0.05


def cell_edges(values):
    values = np.asarray(values, float)
    if len(values) < 2 or np.any(np.diff(values) <= 0):
        raise ValueError("cell coordinates must be increasing")
    return np.r_[
        values[0] - (values[1] - values[0]) / 2,
        (values[:-1] + values[1:]) / 2,
        values[-1] + (values[-1] - values[-2]) / 2,
    ]


def mesh_corners(centers):
    """Display-cell boundaries only; these do not interpolate physical roots."""
    c = np.asarray(centers, float)
    p = np.pad(c, 1, mode="edge")
    p[0, 1:-1] = 2 * c[0] - c[1]
    p[-1, 1:-1] = 2 * c[-1] - c[-2]
    p[:, 0] = 2 * p[:, 1] - p[:, 2]
    p[:, -1] = 2 * p[:, -2] - p[:, -3]
    return (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4


def flux_contours(bm, k, flux):
    """Interpolate in log invariant space only within fully supported grid cells."""
    from contourpy import contour_generator

    if min(flux.shape) < 2 or not np.any(np.isfinite(flux)):
        return
    grid = contour_generator(x=bm, y=k, z=np.ma.masked_invalid(flux), corner_mask=False)
    # Interior levels for Figure 6; the six contour grazes the warped grid edge.
    for level in (2, 3, 4, 5):
        for line in grid.lines(level):
            yield level, line


def _flux_label_position(line):
    """Intersect the plotted log-space contour with K = 1 R_J."""
    for (x0, y0), (x1, y1) in itertools.pairwise(line):
        if y0 * y1 <= 0:
            x = (x0 + x1) / 2 if y0 == y1 else x0 - y0 * (x1 - x0) / (y1 - y0)
            return 10**x, 1.0
    # A partial contour may end before reaching the common label height.
    return 10 ** (line[len(line) // 2] if len(line) > 2 else line.mean(axis=0))


def _flux_display_tail(endpoint, bm, k, flux, bx, ky):
    """Continue at fixed log Bm only across the last plotted half-cell."""
    x, y = endpoint
    for j in range(len(bm) - 1):
        if not np.isfinite(flux[j : j + 2]).all() or bm[j] == bm[j + 1]:
            continue
        t = (x - bm[j]) / (bm[j + 1] - bm[j])
        if not 0 <= t <= 1 or not np.isclose(
            y, (1 - t) * k[j] + t * k[j + 1], atol=1.0e-12, rtol=0
        ):
            continue
        # The two adjacent cells have separate, sloping lower edges.
        for i in (j, j + 1):
            if bx[i] == bx[i + 1]:
                continue
            u = (x - bx[i]) / (bx[i + 1] - bx[i])
            edge = (1 - u) * ky[i] + u * ky[i + 1]
            if 0 <= u <= 1 and edge < y:
                return np.array([[x, y], [x, edge]])
    return None


def draw_status_cells(axes, rows):
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle

    radii = sorted({r["r_seed_ref"] for r in rows})
    pitches = sorted({r["alpha_ref_deg"] for r in rows})
    ri, ai = {r: i for i, r in enumerate(radii)}, {a: i for i, a in enumerate(pitches)}
    shape = (len(pitches), len(radii))
    status, bm, k = [np.full(shape, np.nan) for _ in range(3)]
    physical = np.full(shape, np.nan)
    physical_alpha = np.full(shape, np.nan)
    for row in rows:
        i, j = ai[row["alpha_ref_deg"]], ri[row["r_seed_ref"]]
        status[i, j] = list(COLORS).index(row["category"])
        if row.get("matrix_r_eq_ref_RJ") is not None:
            physical[i, j] = row["matrix_r_eq_ref_RJ"]
        if row.get("matrix_alpha_eq_zero_deg") is not None:
            physical_alpha[i, j] = row["matrix_alpha_eq_zero_deg"]
        for grid, key in ((bm, "Bm_ref"), (k, "K_ref")):
            value = row.get(key)
            if value is not None and np.isfinite(value) and value > 0:
                grid[i, j] = np.log10(value)
    ybounds = {}
    for j in range(len(radii)):
        valid = np.flatnonzero(np.isfinite(physical_alpha[:, j]))
        order = valid[np.argsort(physical_alpha[valid, j])]
        if len(order) < 2:
            continue
        edges = cell_edges(physical_alpha[order, j])
        for n, i in enumerate(order):
            ybounds[i, j] = (max(0.0, edges[n]), min(90.0, edges[n + 1]))
    cell_bounds = {}
    for i in range(len(pitches)):
        valid = np.flatnonzero(np.isfinite(physical[i]))
        order = valid[np.argsort(physical[i, valid])]
        if len(order) < 2:
            continue
        edges = cell_edges(physical[i, order])
        for n, j in enumerate(order):
            if (i, j) not in ybounds:
                continue
            y0, y1 = ybounds[i, j]
            bounds = (edges[n], y0, edges[n + 1] - edges[n], y1 - y0)
            cell_bounds[i, j] = bounds
            if np.isfinite(status[i, j]):
                axes[0].add_patch(
                    Rectangle(
                        bounds[:2],
                        *bounds[2:],
                        facecolor=list(COLORS.values())[int(status[i, j])],
                        edgecolor=CELL_EDGE_COLOR,
                        linewidth=CELL_EDGE_WIDTH,
                        antialiased=True,
                        rasterized=True,
                    )
                )
    axes[0].autoscale_view()
    for row in rows:
        i, j = ai[row["alpha_ref_deg"]], ri[row["r_seed_ref"]]
        if row.get("mshell_disagreement") and (i, j) in cell_bounds:
            bounds = cell_bounds[i, j]
            axes[0].add_patch(
                Rectangle(
                    bounds[:2],
                    *bounds[2:],
                    fill=False,
                    edgecolor="#ffdf00",
                    linewidth=1.0,
                    zorder=5,
                )
            )
    # In invariant space the same logical cells are warped, not rectangular.
    bx, ky = mesh_corners(bm), mesh_corners(k)
    polygons, colors, mapped_cells = [], [], set()
    for i, j in np.ndindex(shape):
        if (i, j) not in cell_bounds:
            continue
        corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        points = np.asarray([(10 ** bx[a, b], 10 ** ky[a, b]) for a, b in corners])
        if np.isfinite(status[i, j]) and np.all(np.isfinite(points)):
            polygons.append(points)
            colors.append(list(COLORS.values())[int(status[i, j])])
            mapped_cells.add((i, j))
    if mapped_cells != {key for key in cell_bounds if np.isfinite(status[key])}:
        raise ValueError("Certification panels have different mapped cell sets")
    axes[1].add_collection(
        PolyCollection(
            polygons,
            facecolors=colors,
            edgecolors=CELL_EDGE_COLOR,
            linewidths=CELL_EDGE_WIDTH,
            antialiased=True,
            rasterized=True,
        )
    )
    if options.no_contours:
        return
    flux = np.full(shape, np.nan)
    for row in rows:
        i, j = ai[row["alpha_ref_deg"]], ri[row["r_seed_ref"]]
        if (i, j) in mapped_cells and row["category"] == "closed" and row.get("flux_sample"):
            b, kval, flux[i, j] = row["flux_sample"]
            bm[i, j], k[i, j] = np.log10([b, kval])
    labels = {}
    for level, line in flux_contours(bm, k, flux):
        axes[1].plot(*10**line.T, color="white", lw=0.8, zorder=3)
        for endpoint in line[[0, -1]]:
            tail = _flux_display_tail(endpoint, bm[-1], k[-1], flux[-1], bx[-1], ky[-1])
            if tail is not None:
                axes[1].plot(*10**tail.T, color="white", lw=0.8, zorder=3)
        if level not in labels or len(line) > len(labels[level]):
            labels[level] = line
    for level, line in labels.items():
        axes[1].text(
            *_flux_label_position(line),
            str(level),
            color="white",
            ha="center",
            va="center",
            fontsize=8,
            zorder=4,
            bbox={"fc": COLORS["closed"], "ec": "none", "pad": 0.3},
        )
    axes[1].autoscale_view()


def rows(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-contours", action="store_true", help="Omit the L* overlay.")
options = parser.parse_args()
records = rows("classification.csv")
for row in records:
    for key in row.keys() - {"row_id", "category"}:
        row[key] = float(row[key]) if row[key] else None
    if row["Lstar"]:
        row["flux_sample"] = row["flux_Bm_G"], row["flux_K_RJ"], row["Lstar"]


def setup():
    fig = new_paper_figure(plt)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.21, top=0.87, wspace=0.23)
    for ax, label in zip(axes, ("(a)", "(b)")):
        add_panel_label(ax, label)
        ax.grid(False, which="both", axis="both")
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    return fig, axes


fig, axes = setup()
map_rows = records
draw_status_cells(axes, map_rows)
axes[0].set_xlim(right=6.15)
axes[0].set(xlabel=r"$r_{\rm eq}(0)$ ($R_J$)", ylabel=r"$\alpha_{\rm eq}(0)$ ($^\circ$)")
axes[0].set_yticks([5, 21, 41, 61, 81, 89])
reference_radii = [
    r["matrix_r_eq_ref_RJ"]
    for r in map_rows
    if r.get("matrix_r_eq_ref_RJ") is not None and np.isfinite(r["matrix_r_eq_ref_RJ"])
]
if reference_radii:
    minimum_radius = min(reference_radii)
    left, right = axes[0].get_xlim()
    ticks = [v for v in axes[0].get_xticks() if minimum_radius + 0.05 * (right - left) < v <= right]
    axes[0].set_xticks(
        [minimum_radius, *ticks], [f"{minimum_radius:.2f}", *[f"{v:g}" for v in ticks]]
    )
    axes[0].set_xlim(left, right)
axes[1].set(
    xscale="log", yscale="log", xlabel=r"$B_{m,\rm ref}$ (G)", ylabel=r"$K_{\rm ref}$ ($R_J$)"
)
labels = (
    "Certified trapped trajectory",
    "Atmospheric loss",
    "Drift-orbit bifurcation",
    "Incomplete root recovery",
)
handles = [
    Line2D(
        [],
        [],
        marker="s",
        ls="",
        color=c,
        markerfacecolor=c,
        markeredgecolor=c,
        fillstyle="full",
        label=l,
    )
    for c, l in zip(COLORS.values(), labels)
]
handles.append(
    Line2D(
        [],
        [],
        marker="s",
        ls="",
        markerfacecolor="none",
        markeredgecolor="#ffdf00",
        label="M-shell disagreement",
    )
)
fig.legend(
    handles=handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=8,
    columnspacing=1.0,
    handletextpad=0.4,
)

fig.canvas.draw()
style_paper_figure(fig)
for ax in axes:
    ax.tick_params(which="both", direction="in", right=True)
fig.savefig(OUTPUT, dpi=600)
