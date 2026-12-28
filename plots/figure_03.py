"""Figure 3. One-MeV electron and the stationary branch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_03.pdf"
FONT_SIZE = 8
AAS_TWO_COLUMN_WIDTH_IN = 7.1
PAPER_FIG_SIZE = (AAS_TWO_COLUMN_WIDTH_IN, 3.6)
PAPER_LEFT_PANEL_RECT = [0.055, 0.145, 0.593, 0.78]
PAPER_RIGHT_PANEL_RECTS = (
    [0.660, 0.680, 0.210, 0.245],
    [0.660, 0.275, 0.210, 0.245],
)
PAPER_R_RESIDUAL_RECT = [0.660, 0.560, 0.210, 0.080]
PAPER_ALPHA_RESIDUAL_RECT = [0.660, 0.145, 0.210, 0.085]
PAPER_CBAR_RECTS = (
    [0.880, 0.680, 0.008, 0.245],
    [0.880, 0.275, 0.008, 0.245],
    [0.896, 0.275, 0.008, 0.245],
)
# The bundled Courier-compatible face used by the root-context reference.
PAPER_FONT = "Nimbus Mono PS"
PARTICLE_ODE_COLOR = "#9c179e"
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


branch = load("branch_3.csv")
mshell = load("mshell_3.csv")[:, 1:4]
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

events = load("electron.csv")
positions = events[:, 1:4]
event_r = np.linalg.norm(positions, axis=1)
event_pitch = np.degrees(np.arcsin(np.sqrt(events[:, 4] / events[:, 5])))
# Assign each independent minimum-B event to the nearest branch point in 3D.
indices = np.array([np.argmin(np.linalg.norm(xyz - p, axis=1)) for p in positions])
west = np.degrees(np.unwrap(np.radians(phi[indices])))
orbit(xyz, lw=2.35, color="#35d070", label="Invariant branch", zorder=6)
orbit(positions, lw=1.55, color=PARTICLE_ODE_COLOR, label="Particle (ODE)", ls="--", zorder=8)
orbit(mshell, lw=1.9, color="#f0a202", label="M-shell", ls=(0, (5, 2)), zorder=7)
view.legend(loc="upper left", frameon=False, labelcolor="white", handlelength=1.4)
x, y = project(positions)
j = np.argmin(abs(west - 90))
view.annotate(
    "",
    (x[j + 11], y[j + 11]),
    (x[j - 10], y[j - 10]),
    arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": PARTICLE_ODE_COLOR},
    zorder=10,
)
scene = np.vstack((xyz, positions))
aspect = (
    PAPER_LEFT_PANEL_RECT[3] * PAPER_FIG_SIZE[1] / (PAPER_LEFT_PANEL_RECT[2] * PAPER_FIG_SIZE[0])
)
extent = max(
    1.5, np.abs(scene @ horizontal).max() + 0.2, (np.abs(scene @ vertical).max() + 0.2) / aspect
)
view.set(xlim=(-extent, extent), ylim=(-extent * aspect, extent * aspect))
view.set_xticks([-1, 0, 1])
view.set_yticks([-1, 0, 1])

for i, (values, observed, cmap, label, difference) in enumerate(
    [
        (
            radius,
            event_r,
            "cool_r",
            r"$r_{\rm eq}$ ($R_J$)",
            r"$\Delta r_{\rm eq}$" + "\n" + r"($R_J$)",
        ),
        (
            alpha,
            event_pitch,
            green,
            r"$\alpha_{\rm eq}$ ($^\circ$)",
            r"$\Delta\alpha$" + "\n" + r"($^\circ$)",
        ),
    ]
):
    ax = fig.add_axes(PAPER_RIGHT_PANEL_RECTS[i])
    add_panel_label(ax, ["(b)", "(c)"][i])
    pad = 0.04 * np.ptp(values) if i else 0.0
    norm = Normalize(values.min() - pad, values.max() + pad)
    points = ax.scatter(phi, values, c=values, norm=norm, cmap=cmap, s=8)
    ax.plot(west, observed, color="white", lw=2.4, zorder=4)
    ax.plot(west, observed, color=PARTICLE_ODE_COLOR, lw=1.35, ls="--", zorder=5)
    ax.axhline(values[0], color=".25", lw=0.8, ls=":")
    style_longitude_panel(ax)
    ax.tick_params(which="both", left=False, right=True, labelleft=False, labelbottom=False)
    bar = fig.colorbar(points, cax=fig.add_axes(PAPER_CBAR_RECTS[i]))
    bar.set_label(label, labelpad=4)
    bar.ax.yaxis.set_major_locator(MaxNLocator(3))
    bar.minorticks_on()
    bar.ax.tick_params(pad=2)
    sub = fig.add_axes([PAPER_R_RESIDUAL_RECT, PAPER_ALPHA_RESIDUAL_RECT][i])
    sub.plot(west, observed - values[indices], color=PARTICLE_ODE_COLOR, lw=0.8)
    sub.axhline(0.0, color=".25", lw=0.55)
    sub.set_ylabel(difference)
    sub.yaxis.tick_right()
    sub.yaxis.set_label_position("right")
    sub.yaxis.set_major_locator(MaxNLocator(2))
    style_longitude_panel(sub, thin=True)
    sub.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    sub.yaxis.set_offset_position("right")
    sub.tick_params(labelbottom=bool(i))
sub.set_xlabel(r"System III west longitude ($^\circ$)")
style_paper_figure(fig)
for axis in (view.xaxis, view.yaxis):
    axis.set_minor_locator(AutoMinorLocator(5))
    axis.set_zorder(100)
view.tick_params(which="both", color="white", direction="in", left=True, right=True, bottom=True, top=False)
fig.savefig(OUTPUT)
