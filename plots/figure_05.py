"""Figure 5. Magnetic profiles at the two interruptions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figure_05.pdf"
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


def northern_leg(record):
    legs = record["profiles"][-1]
    return max(legs, key=lambda leg: leg["endpoint_xyz_RJ"][2])


def render(chosen, settings, crop):
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    fig = new_paper_figure(plt)
    ax = fig.add_axes([0.10, 0.50, 0.70, 0.45])
    ax.set(
        facecolor="black", aspect="equal", xlabel="Horizontal ($R_J$)", ylabel="Vertical ($R_J$)"
    )
    left_anchor = np.asarray(northern_leg(chosen[0][3])["endpoint_xyz_RJ"])
    right_anchor = np.asarray(northern_leg(chosen[1][3])["endpoint_xyz_RJ"]) * [-1, -1, 1]
    facing = left_anchor[:2] / np.linalg.norm(left_anchor[:2]) + right_anchor[:2] / np.linalg.norm(
        right_anchor[:2]
    )
    view_longitude = float(np.degrees(-np.arctan2(facing[1], facing[0])) % 360)
    los, e1, e2 = projection_basis(np.radians(view_longitude), sub_obs_lat_deg=0.0)
    horizontal_reflected = bool(left_anchor @ e1 > 0)
    if horizontal_reflected:
        e1 = -e1

    cap_z = crop
    ax.set(xlim=(-0.65, 0.65), ylim=(cap_z, 1.22))
    visible = draw_planet(ax, los, e1, e2, settings["a_RJ"], settings["c_RJ"])
    green, red = "#35b779", "#e34a33"
    strength_cmap = plt.get_cmap("plasma")
    local_cmap = plt.get_cmap("Spectral")
    norm = Normalize(0, np.ceil(max(p[3]["sample"]["Bm_from_mu"] for p in chosen)))
    local_norm = Normalize(-20.0, 0.0)
    strength_axes = []

    for n, (kind, case, before, after) in enumerate(chosen):
        launch_phi = case["approach_launch_longitude_deg"]
        ax.text(
            0.04 if n == 0 else 0.96,
            0.76,
            rf"${launch_phi:g}^\circ\,\mathrm{{W}}$",
            transform=ax.transAxes,
            color="white",
            ha="left" if n == 0 else "right",
            zorder=10,
        )
        # Rotation about the polar axis changes presentation, not the sampled shape.
        rotation = np.diag([1.0, 1.0, 1.0]) if n == 0 else np.diag([-1.0, -1.0, 1.0])
        north = northern_leg(after)
        for leg in after["profiles"][-1]:
            features = leg["extrema"] + leg["mirror_crossings"]
            order = np.argsort(list(leg["s_RJ"]) + [p["s_RJ"] for p in features])
            xyz = (
                np.asarray(list(leg["xyz_RJ"]) + [p["xyz_RJ"] for p in features])[order]
                @ rotation.T
            )
            xy = np.column_stack([xyz @ e1, xyz @ e2])
            mask = visible(xyz)
            segments = np.stack([xy[:-1], xy[1:]], axis=1)
            use = mask[:-1] & mask[1:]
            bb = np.asarray(list(leg["B_gauss"]) + [p["B_gauss"] for p in features])[order]
            arc = np.asarray(list(leg["s_RJ"]) + [p["s_RJ"] for p in features])[order]
            use &= np.diff(arc) > 0
            collection = LineCollection(
                segments[use], cmap=strength_cmap, norm=norm, linewidths=2.0, zorder=4
            )
            collection.set_array(((bb[:-1] + bb[1:]) / 2)[use])
            ax.add_collection(collection)
        if n == 0:
            anchor = np.asarray(north["endpoint_xyz_RJ"]) @ rotation.T
        else:
            peak = max(
                (p for p in north["extrema"] if p["kind"] == "maximum"), key=lambda p: p["B_gauss"]
            )
            anchor = np.asarray(peak["xyz_RJ"]) @ rotation.T

        inner_xyz = np.asarray(case["inner_zoom_xyz_RJ"])
        inner_b = np.asarray(case["inner_zoom_B_gauss"])
        projected = inner_xyz @ rotation.T
        local_xy = np.column_stack([projected @ e1, projected @ e2])
        center = local_xy.mean(axis=0)
        local_xy -= center
        half = 0.6 * max(np.ptp(local_xy, axis=0))
        zoom = ax.inset_axes([0.28 + n * 0.22, 0.30, 0.22, 0.44], zorder=9)
        zoom.set(facecolor="#111111", xlim=(-half, half), ylim=(-half, half), aspect="equal")
        zoom.set_xticks([])
        zoom.set_yticks([])
        for spine in zoom.spines.values():
            spine.set_color(".6")
            spine.set_linewidth(0.5)
        segments = np.stack([local_xy[:-1], local_xy[1:]], axis=1)
        collection = LineCollection(segments, cmap=local_cmap, norm=local_norm, linewidths=3)
        collection.set_array(
            ((inner_b[:-1] + inner_b[1:]) / 2 - after["sample"]["Bm_from_mu"]) * 1e6
        )
        zoom.add_collection(collection)
        fig.add_artist(
            ConnectionPatch(
                xyA=(anchor @ e1, anchor @ e2),
                coordsA=ax.transData,
                xyB=((0 if n == 0 else 1), 0.4),
                coordsB=zoom.transAxes,
                arrowstyle="<-",
                mutation_scale=7,
                shrinkA=10,
                shrinkB=3,
                connectionstyle=f"arc3,rad={0.12 if n == 0 else -0.12}",
                color=".8",
                lw=0.65,
                zorder=8,
            )
        )
        inset = fig.add_axes([0.10 + n * 0.42, 0.16, 0.36, 0.18])
        add_panel_label(inset, ("(b)", "(c)")[n], y=1.06)
        strength_axes.append(inset)

        continuation = case["local_formal_continuation"]
        bounds, heights = [], []
        for rec, color, style in ((before, green, "-"), (after, red, "--")):
            leg = northern_leg(rec)
            bm = rec["sample"]["Bm_from_mu"]
            end = leg["s_RJ"][-1]
            if n == 0:
                xx = np.asarray(leg["boundary_zoom_s_RJ"]) - end
                yy = np.asarray(leg["boundary_zoom_B_gauss"]) / bm - 1
                bounds.extend([r["s_RJ"] - end for r in leg["mirror_crossings"]] + [0.0])
                heights.append(abs(leg["endpoint_B_gauss"] / bm - 1))
            else:
                peak = max(
                    (p for p in leg["extrema"] if p["kind"] == "maximum"),
                    key=lambda p: p["B_gauss"],
                )
                xx = np.asarray(peak["zoom_s_offset_RJ"]) + peak["s_RJ"] - end
                yy = np.asarray(peak["zoom_B_over_Bm_minus_one"])
                bounds.extend([min(xx), max(xx)])
                heights.append(abs(peak["B_gauss"] / bm - 1))
            inset.plot(xx, yy, color=color, lw=1.15, ls=style)
            for crossing in leg["mirror_crossings"]:
                inset.plot(crossing["s_RJ"] - end, 0, "o", mfc=color, mec=color, ms=3, zorder=6)
        if continuation:
            bounds.append(continuation["s_RJ"][-1])
            inset.plot(
                continuation["s_RJ"],
                continuation["B_over_Bm_minus_one"],
                color=red,
                ls=":",
                lw=1.15,
            )
            inset.plot(continuation["s_RJ"][-1], 0, "o", mfc=red, mec=red, ms=3)
        width = max(max(bounds) - min(bounds), 1e-7)
        amplitude = max(max(heights) * 3, 1e-9)
        inset.set(
            xlim=(min(bounds) - 0.15 * width, max(bounds) + 0.15 * width),
            ylim=(-amplitude, amplitude),
        )
        inset.axhline(0, color=".3", lw=0.6, ls=":")
        inset.text(0.02, 0.54, "$B = B_m$", transform=inset.transAxes, va="bottom")
        if n == 0:
            inset.axvspan(0, inset.get_xlim()[1], color=".94", zorder=0)
            inset.axvline(0, color=".5", lw=0.7)
            inset.text(0.04, 0.91, "Exterior", transform=inset.transAxes, va="top")
            inset.text(0.96, 0.91, "Interior", transform=inset.transAxes, ha="right", va="top")
            inset.annotate(
                "Formal\nmirror",
                xy=(continuation["s_RJ"][-1], 0),
                xytext=(inset.get_xlim()[1] / 2, 0.12),
                textcoords=("data", "axes fraction"),
                ha="center",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": red, "lw": 0.6},
                color=red,
            )
        else:
            inset.text(
                0.96,
                0.90,
                "Peak below $B_m$",
                transform=inset.transAxes,
                ha="right",
                va="top",
                color=red,
            )
        inset.xaxis.set_major_locator(MaxNLocator(3))
        inset.xaxis.set_minor_locator(AutoMinorLocator(2))
        inset.ticklabel_format(
            axis="x", style="sci", scilimits=(0, 0), useMathText=True, useOffset=False
        )
        inset.yaxis.set_major_locator(MaxNLocator(3))
        inset.yaxis.set_minor_locator(AutoMinorLocator(2))
        inset.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        inset.yaxis.set_offset_position("right")
        if n == 0:
            inset.set_ylabel("$B/B_m - 1$", labelpad=2)
        inset.set_xlabel(r"$s-s_{\rm atm}$ ($R_J$)", labelpad=3)
        inset.grid(False)
    ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
    ax.set_yticks([0.9, 1.0, 1.1, 1.2])
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(False)
    add_panel_label(ax, "(a)")
    local_cax = ax.inset_axes([0.32, 0.965, 0.36, 0.025], zorder=9)
    local_bar = fig.colorbar(
        ScalarMappable(norm=local_norm, cmap=local_cmap), cax=local_cax, orientation="horizontal"
    )
    local_bar.set_ticks([-20, -10, 0])
    local_bar.ax.tick_params(colors="white", length=2, pad=2)
    local_bar.set_label(r"Local $B - B_m$ ($\mu$G)", color="white", labelpad=2)
    cax = fig.add_axes([0.90, 0.48, 0.015, 0.43])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=strength_cmap), cax=cax)
    bar.set_ticks([0, norm.vmax / 2, norm.vmax])
    bar.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    bar.set_label(r"$|B|$ (G)", labelpad=3)
    fig.legend(
        handles=[
            Line2D([], [], color=c, lw=1.5, ls=style, label=l)
            for c, style, l in [
                (green, "-", "Mirrors above atmosphere"),
                (red, "--", "Reaches atmosphere"),
            ]
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
    )
    style_paper_figure(fig)
    for panel in (ax, *strength_axes):
        panel.tick_params(which="both", color="black", direction="out", pad=2,
                          right=True, labelright=False)
    fig.canvas.draw()
    bounds = ax.get_position()
    gap = 0.075
    width = (bounds.width - gap) / 2
    for n, strength_ax in enumerate(strength_axes):
        strength_ax.set_position([bounds.x0 + n * (width + gap), 0.16, width, 0.21])
    cax.set_position([bounds.x1 + 0.025, bounds.y0, 0.015, bounds.height])
    contrast_colorbar_ticks(bar)
    contrast_colorbar_ticks(local_bar)

    fig.savefig(OUTPUT)


context = json.loads((DATA / "profiles.json").read_text())
render(context["cases"], context["settings"], context["vertical_crop_RJ"])
