"""Figure 2. Branch with atmospheric intersections at 21 degrees."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_02.pdf"
FONT_SIZE = 8
AAS_TWO_COLUMN_WIDTH_IN = 7.1
PAPER_FIG_SIZE = (AAS_TWO_COLUMN_WIDTH_IN, 3.6)
PAPER_LEFT_PANEL_RECT = [0.055, 0.145, 0.593, 0.78]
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


def style_longitude_panel(
    ax: Any,
    *,
    xlim: tuple[float, float] = (0.0, 360.0),
    thin: bool = False,
) -> None:
    ax.set_xlim(float(xlim[0]), float(xlim[1]))
    ax.grid(False)
    ax.xaxis.set_major_locator(MultipleLocator(60.0))
    ax.xaxis.set_minor_locator(MultipleLocator(10.0))
    ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    major_width = 0.6 if thin else 0.8
    minor_width = 0.4 if thin else 0.6
    ax.tick_params(
        axis="both",
        which="major",
        length=3.6 if thin else 4.0,
        width=major_width,
        labelsize=FONT_SIZE,
    )
    ax.tick_params(axis="both", which="minor", length=1.9 if thin else 2.2, width=minor_width)


def label_seeded_ordinate(panel, *bars):
    """One numbered axis and identical vertical coordinates for every color key."""
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    def ticks():
        return MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10])

    panel.yaxis.set_major_locator(ticks())
    panel.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    panel.tick_params(
        axis="y", which="both", left=True, right=True, labelleft=True, labelright=False, pad=2
    )
    for bar in bars:
        if bar is None:
            continue
        bar.ax.yaxis.set_major_locator(ticks())
        bar.ax.yaxis.set_minor_locator(AutoMinorLocator(4))
        bar.ax.tick_params(
            axis="y", which="both", right=True, left=False, labelright=False, labelleft=False
        )


def projection_basis(
    sub_obs_lon_rad: float,
    sub_obs_lat_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (los_hat, e1, e2) for projecting 3-D Jovicentric Cartesian
    coordinates onto the sky plane seen from sub_obs_lon_rad
    (System III west-positive radians) and sub_obs_lat_deg.

    e1  – horizontal sky axis  (positive right)
    e2  – vertical sky axis    (positive up)
    """
    obs_lon_east = -sub_obs_lon_rad
    obs_lat_rad = np.deg2rad(float(sub_obs_lat_deg))
    cos_lon = np.cos(obs_lon_east)
    sin_lon = np.sin(obs_lon_east)
    cos_lat = np.cos(obs_lat_rad)
    sin_lat = np.sin(obs_lat_rad)
    obs_hat = np.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], dtype=float)
    los_hat = -obs_hat
    north = np.array([0.0, 0.0, 1.0], dtype=float)
    e1 = np.cross(north, los_hat)
    if np.linalg.norm(e1) < 1.0e-12:
        fallback = np.array([0.0, 1.0, 0.0], dtype=float)
        e1 = np.cross(fallback, los_hat)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(los_hat, e1)
    e2 /= np.linalg.norm(e2)
    return los_hat, e1, e2


def draw_planet(ax, los, e1, e2, a, c, *, label_grid=False):
    # Ray/ellipsoid intersections give the physical oblate limb and occlusion.
    axes = np.array([a, a, c])
    A = np.sum((los / axes) ** 2)
    basis = np.stack([e1, e2])
    transform = np.linalg.cholesky((basis * axes**2) @ basis.T)
    angle = np.linspace(0, 2 * np.pi, 721)
    limb = transform @ np.stack([np.cos(angle), np.sin(angle)])
    ax.fill(limb[0], limb[1], color="black", zorder=2)
    ax.plot(limb[0], limb[1], color=".65", lw=0.8, zorder=3)
    for latitude in (-60, -30, 0, 30, 60):
        longitude = np.linspace(0, 2 * np.pi, 721)
        lat = np.radians(latitude)
        xyz = np.column_stack(
            [
                a * np.cos(lat) * np.cos(longitude),
                a * np.cos(lat) * np.sin(longitude),
                np.full_like(longitude, c * np.sin(lat)),
            ]
        )
        if label_grid:
            # Label planetocentric latitude, not the ellipsoid parameter angle.
            radius = 1 / np.sqrt((np.cos(lat) / a) ** 2 + (np.sin(lat) / c) ** 2)
            xyz = radius * np.column_stack(
                [
                    np.cos(lat) * np.cos(longitude),
                    np.cos(lat) * np.sin(longitude),
                    np.full_like(longitude, np.sin(lat)),
                ]
            )
        front = (xyz / axes**2) @ los <= 0
        ax.plot(
            np.where(front, xyz @ e1, np.nan),
            np.where(front, xyz @ e2, np.nan),
            color="white",
            alpha=0.45,
            lw=0.4,
            zorder=3,
        )
        if label_grid and latitude != 0 and np.any(front):
            indices = np.flatnonzero(front)
            i = indices[np.argmax((xyz @ e1)[indices])]
            ax.annotate(
                rf"${latitude}^\circ$",
                (xyz[i] @ e1, xyz[i] @ e2),
                xytext=(4, 0),
                textcoords="offset points",
                color="white",
                ha="left",
                va="center",
                bbox={"facecolor": "black", "edgecolor": "none", "pad": 0.4},
                zorder=20,
            )
    observer_west = np.degrees(np.arctan2(los[1], -los[0])) % 360
    for longitude in np.arange(0, 360, 30):
        lat = np.linspace(-np.pi / 2, np.pi / 2, 361)
        lon = np.radians(longitude)
        xyz = np.column_stack(
            [a * np.cos(lat) * np.cos(lon), a * np.cos(lat) * np.sin(lon), c * np.sin(lat)]
        )
        front = (xyz / axes**2) @ los <= 0
        ax.plot(
            np.where(front, xyz @ e1, np.nan),
            np.where(front, xyz @ e2, np.nan),
            color="white",
            alpha=0.45,
            lw=0.4,
            zorder=3,
        )
        west = (-longitude) % 360
        separation = (west - observer_west + 180) % 360 - 180
        if label_grid and abs(separation) <= 45 and np.any(front):
            label_lat = np.radians(30.0 if los[2] < 0 else -30.0)
            radius = 1 / np.sqrt((np.cos(label_lat) / a) ** 2 + (np.sin(label_lat) / c) ** 2)
            anchor = radius * np.array(
                [
                    np.cos(label_lat) * np.cos(lon),
                    np.cos(label_lat) * np.sin(lon),
                    np.sin(label_lat),
                ]
            )
            if (anchor / axes**2) @ los > 0:
                continue
            position = (anchor @ e1, anchor @ e2)
            offset = (0, -5) if abs(separation) <= 15 else (5 * np.sign(position[0]), -5)
            ax.annotate(
                rf"${west}^\circ$W",
                position,
                xytext=offset,
                textcoords="offset points",
                color="white",
                ha="center",
                va="top",
                bbox={"facecolor": "black", "edgecolor": "none", "pad": 0.4},
                arrowprops={"arrowstyle": "-", "color": ".7", "lw": 0.4},
                zorder=20,
            )

    def visible(xyz):
        xyz = np.asarray(xyz)
        plane = (xyz @ e1)[:, None] * e1 + (xyz @ e2)[:, None] * e2
        B = 2 * np.sum(plane * los / axes**2, axis=1)
        C = np.sum((plane / axes) ** 2, axis=1) - 1
        disc = B * B - 4 * A * C
        front = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
        return (disc < 0) | (xyz @ los <= front + 1e-8)

    return visible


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


def load(name):
    return np.loadtxt(DATA / name, delimiter=",", skiprows=1, ndmin=2)


def project(xyz):
    return xyz @ horizontal, xyz @ vertical


def orbit(points, **kwargs):
    view.plot(*project(np.vstack([points, points[0]])), **kwargs)


branch = load("branch_2.csv")
mshell = load("mshell_2.csv")[:, 1:4]
phi, alpha = branch[:, 0], branch[:, 2]
xyz = branch[:, 3:6]
radius = np.linalg.norm(xyz, axis=1)
green = LinearSegmentedColormap.from_list("trapped", ["#2ca02c", "#f0e442"])
fig = new_paper_figure(plt)
view = fig.add_axes(PAPER_LEFT_PANEL_RECT, facecolor="black")
los, horizontal, vertical = projection_basis(0.0, 60.0)
draw_planet(view, los, horizontal, vertical, 1.0, 1.0, label_grid=True)
view.set(xlabel=r"Horizontal ($R_J$)", ylabel=r"Vertical ($R_J$)", aspect="equal")
view.grid(False)
add_panel_label(view, "(a)")

loss = branch[:, 6].astype(bool)
hot = LinearSegmentedColormap.from_list("loss", plt.cm.magma(np.linspace(0.28, 0.92, 256)))
rn = Normalize(radius.min() - 0.08 * np.ptp(radius), radius.max() + 0.15 * np.ptp(radius))
an = Normalize(alpha.min() - 0.08 * np.ptp(alpha), alpha.max() + 0.08 * np.ptp(alpha))
view.set(xlim=(-3, 3), ylim=(-2, 2))
view.set_xticks(np.arange(-3, 4))
view.get_xticklabels()[-1].set_ha("right")
view.set_yticks(np.arange(-2, 3))
parts = [DATA / f"bounce_2.npz.part{i}" for i in range(1, 5)]
with np.load(BytesIO(b"".join(part.read_bytes() for part in parts))) as legs:
    traced = sorted({int(k.split("_")[1]) for k in legs.files})
    for key in legs.files:
        j = int(key.split("_")[1])
        _, r, theta, west, _ = legs[key][::5].T
        points = np.column_stack(
            [r * np.sin(theta) * np.cos(west), -r * np.sin(theta) * np.sin(west), r * np.cos(theta)]
        )
        color = (hot if loss[j] else green)(an(alpha[j]))
        front = (points @ los) < 0
        for mask, layer in [(front, 6), (~front, 1)]:
            view.plot(
                *project(np.where(mask[:, None], points, np.nan)),
                color=color,
                lw=1.1,
                alpha=0.92,
                zorder=layer,
            )
orbit(mshell, color="#f0a202", lw=1.9, ls=(0, (5, 2)), label="M-shell", zorder=9)
t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
orbit(
    radius[0] * np.column_stack([np.cos(t), np.sin(t), t * 0]),
    color="white",
    lw=1.5,
    ls=(0, (2, 2)),
    label="Dipole L-shell",
    zorder=8,
)
view.scatter(*project(xyz[traced]), c=radius[traced], cmap="cool_r", norm=rn, s=18, lw=0, zorder=10)
view.legend(
    loc="upper left",
    frameon=False,
    labelcolor="white",
    handlelength=1.0,
    handletextpad=0.4,
    labelspacing=0.2,
)
flux = np.genfromtxt(DATA / "flux.csv", delimiter=",", skip_header=1)
lstar = np.mean(flux[1, -2:])
view.text(
    0.98,
    0.96,
    rf"$L^\ast = {lstar:.3f}$",
    color="white",
    ha="right",
    va="top",
    transform=view.transAxes,
)


def color_keys():
    include_loss = True
    width, height = np.array(PAPER_FIG_SIZE) * 72
    values = np.linspace(0, 1, 12)
    entries = [
        (188.0 if include_loss else 199.0, r"$r_{\rm eq}$ ($R_J$)", plt.get_cmap("cool_r")(values)),
        (
            199.0 if include_loss else 210.0,
            "Trapped",
            LinearSegmentedColormap.from_list("key_trapped", ["#2ca02c", "#f0e442"])(values),
        ),
    ]
    if include_loss:
        entries.append((210.0, "Loss", plt.get_cmap("magma")(np.linspace(0.28, 0.92, len(values)))))
    axes = fig.add_axes([0, 0, 1, 1], zorder=100)
    axes.set(xlim=(0, width), ylim=(height, 0))
    axes.axis("off")
    axes.text(
        255 if include_loss else 260,
        204.5 if include_loss else 212.5,
        r"$\alpha_{\rm eq}$ ($^\circ$)",
        color="white",
        fontsize=8,
        ha="right",
        va="center" if include_loss else "baseline",
    )
    if include_loss:
        axes.plot(
            [264, 261, 261, 264], [194, 194, 215, 215], color="white", lw=0.6, solid_capstyle="butt"
        )
    for y, label, colors in entries:
        axes.text(299, y + 2.5, label, color="white", fontsize=8, ha="right", va="baseline")
        axes.scatter(
            np.linspace(305, 324, len(values)),
            np.full(len(values), y),
            c=colors,
            s=9,
            edgecolors="none",
            linewidths=0,
        )


color_keys()
upper = fig.add_axes([0.71, 0.631, 0.21, 0.294])
residual = fig.add_axes([0.71, 0.487, 0.21, 0.096])
lower = fig.add_axes([0.71, 0.145, 0.21, 0.294])
for ax in [upper, residual, lower]:
    style_longitude_panel(ax, xlim=(-6, 366), thin=True)
    ax.tick_params(labelbottom=ax is lower, axis="x")
    ax.tick_params(axis="y", which="both", right=True, pad=2)
add_panel_label(upper, "(b)")
add_panel_label(lower, "(c)")
upper.scatter(phi, radius, c=radius, norm=rn, cmap="cool_r", s=3)
lower.scatter(phi[~loss], alpha[~loss], c=alpha[~loss], norm=an, cmap=green, s=3)
upper.set_ylim(rn.vmin, rn.vmax)
lower.set_ylim(an.vmin, an.vmax)
lower.set_xlabel(r"System III west longitude ($^\circ$)")
residual.plot(phi, radius - radius[0], color=".3", lw=0.9)
residual.set_ylabel(r"$\Delta r_{\rm eq}$" + "\n" + r"($R_J$)")
residual.yaxis.set_label_position("right")
residual.yaxis.set_major_locator(MaxNLocator(2))
residual.set_ylim(
    bottom=min(0.0, (radius - radius[0]).min()) - 0.02, top=(radius - radius[0]).max() + 0.02
)
edges = np.r_[0.0, (phi[1:] + phi[:-1]) / 2, 360.0]
upper.pcolormesh(
    edges,
    [0.950, 0.976],
    loss[None, :].astype(float),
    rasterized=True,
    cmap=ListedColormap(["#2ca02c", "#d62728"]),
    vmin=0,
    vmax=1,
    transform=upper.get_xaxis_transform(),
    zorder=12,
)
keys = [("Trapped", "#2ca02c")]
bars = [(upper, rn, "cool_r", 0.93), (lower, an, green, 0.93)]
lower.scatter(phi[loss], alpha[loss], c=alpha[loss], cmap=hot, norm=an, s=3)
bars.append((lower, an, hot, 0.946))
keys.append(("Loss cone", "#d62728"))
other = load("other_roots.csv")
for ax, y in [(upper, other[:, 2]), (lower, other[:, 3])]:
    selected = np.array([np.argmin(abs(phi - p)) for p in other[:, 0]])
    both = np.r_[y, (radius if ax is upper else alpha)[selected]]
    ax.scatter(
        np.tile(other[:, 0], 2),
        both,
        s=10,
        facecolors="none",
        edgecolors="black",
        lw=0.6,
        zorder=20,
    )

for i, (label, color) in enumerate(keys):
    upper.text(0.91, 0.86 - i * 0.13, label, transform=upper.transAxes, ha="right", va="center")
    upper.scatter(0.955, 0.86 - i * 0.13, s=9, color=color, transform=upper.transAxes)
for ax, norm, cmap, x in bars:
    cbax = fig.add_axes([x, ax.get_position().y0, 0.008, 0.294])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbax)
    if ax is upper or x == bars[-1][-1]:
        bar.set_label(
            r"$r_{\rm eq}$ ($R_J$)" if ax is upper else r"$\alpha_{\rm eq}$ ($^\circ$)", labelpad=4
        )
    label_seeded_ordinate(ax, bar)
style_paper_figure(fig)
for axis in (view.xaxis, view.yaxis):
    axis.set_minor_locator(AutoMinorLocator(5))
    axis.set_zorder(100)
view.tick_params(which="both", color="white", direction="in", left=True, right=True, bottom=True, top=False)
fig.savefig(OUTPUT, dpi=300)
