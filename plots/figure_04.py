"""Figure 4. Root loss and particle interception."""

from __future__ import annotations

import json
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
OUTPUT = HERE / "figure_04.pdf"
FONT_SIZE = 8
AAS_TWO_COLUMN_WIDTH_IN = 7.1
PAPER_FIG_SIZE = (AAS_TWO_COLUMN_WIDTH_IN, 3.6)
PAPER_LEFT_PANEL_RECT = [0.055, 0.145, 0.593, 0.78]
PAPER_TWO_PANEL_RECTS = (
    [0.660, 0.570, 0.230, 0.355],
    [0.660, 0.145, 0.230, 0.355],
)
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


COLORS = {"TRAPPED_ROOT": "#278d53", "LOSS_CONE_ROOT": "#c13f4d", "UNRESOLVED": "#a0a0a0"}
PHYSICAL_BRANCH_LINEWIDTH = 2.4


def centered_dot_key(panel, entries, *, top=0.84, step=0.11):
    """Stack centered labels with a common marker column to their left."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    font = FontProperties(family=PAPER_FONT, size=FONT_SIZE)
    width = panel.get_position().width * panel.figure.get_figwidth() * 72
    text_width = max(TextPath((0, 0), label, prop=font).get_extents().width for label, _ in entries)
    marker_x = 0.5 - text_width / (2 * width) - 0.06
    for index, (label, color) in enumerate(entries):
        y = top - index * step
        panel.plot(
            marker_x,
            y,
            marker="o",
            ms=3,
            color=color,
            ls="none",
            transform=panel.transAxes,
            zorder=10,
        )
        panel.text(
            0.5,
            y,
            label,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            transform=panel.transAxes,
            zorder=10,
        )


def sample_cells(phi, bounds):
    phi = np.asarray(phi, float)
    if phi.size == 0 or np.any(np.diff(phi) <= 0):
        raise ValueError("Sorted unique longitude samples required")
    return np.r_[bounds[0], (phi[:-1] + phi[1:]) / 2, bounds[1]]


def accepted_segments(records, values):
    """Never join through an unresolved sample or a missing plotted value."""
    segments = []
    for i in range(len(records) - 1):
        if all(
            records[j]["root_state"] != "UNRESOLVED" and np.isfinite(values[j]) for j in (i, i + 1)
        ):
            segments.append((i, i + 1))
    return segments


def unresolved_gap_segments(records, coords):
    """Bracket unresolved runs for display guides only; never extrapolate."""
    finite = np.flatnonzero(np.all(np.isfinite(coords), axis=1))
    return [
        (i, j)
        for i, j in itertools.pairwise(finite)
        if j > i + 1 and all(r["root_state"] == "UNRESOLVED" for r in records[i + 1 : j])
    ]


def trajectory_in_front(points, root_segments, los, e1, e2):
    """Compare depth with the nearest projected root segment, including its slope.

    The line of sight points away from the observer, so smaller depth is nearer.
    This comparison affects drawing order only; it does not move either curve.
    """
    points = np.asarray(points, float)
    projected = np.column_stack((points @ e1, points @ e2))
    distance = np.full(len(points), np.inf)
    root_depth = np.full(len(points), np.inf)
    for segment in root_segments:
        segment = np.asarray(segment, float)
        ends = np.column_stack((segment @ e1, segment @ e2))
        delta = ends[1] - ends[0]
        norm = delta @ delta
        fraction = (
            np.clip((projected - ends[0]) @ delta / norm, 0.0, 1.0)
            if norm
            else np.zeros(len(points))
        )
        separation = np.sum((projected - ends[0] - fraction[:, None] * delta) ** 2, axis=1)
        nearer = separation < distance
        depth = segment @ los
        root_depth[nearer] = (depth[0] + fraction * (depth[1] - depth[0]))[nearer]
        distance[nearer] = separation[nearer]
    return points @ los <= root_depth


def cartesian_from_rtp(r, theta, west):
    return r * np.array(
        [np.sin(theta) * np.cos(west), -np.sin(theta) * np.sin(west), np.cos(theta)]
    )


def render(records, particle_traces, settings):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import (
        AutoMinorLocator,
        MultipleLocator,
        SymmetricalLogLocator,
    )
    from matplotlib.transforms import offset_copy

    # Camera direction only; never drawn or reported as an impact.
    center = math.radians(np.mean([r["phi_seed_deg"] for r in records]))
    hit = np.array([math.cos(center), -math.sin(center), 1.0])
    fig = new_paper_figure(plt)
    left = fig.add_axes(PAPER_LEFT_PANEL_RECT)
    upper = fig.add_axes(PAPER_TWO_PANEL_RECTS[0])
    lower = fig.add_axes(PAPER_TWO_PANEL_RECTS[1], sharex=upper)
    left.set_facecolor("black")
    los, e1, e2 = projection_basis(
        float(np.arctan2(-hit[1], hit[0])), sub_obs_lat_deg=60.0 if hit[2] >= 0 else -60.0
    )
    visible = draw_planet(left, los, e1, e2, settings["a_RJ"], settings["c_RJ"], label_grid=True)
    impact_display_top = 0.0
    phi = np.array([r["phi_seed_deg"] for r in records])
    radius = np.array(
        [r.get("r_eq_RJ", np.nan) if r["root_state"] != "UNRESOLVED" else np.nan for r in records]
    )
    segments = accepted_segments(records, radius)
    coords = np.full((len(records), 3), np.nan)
    for i, record in enumerate(records):
        if np.isfinite(radius[i]):
            coords[i] = cartesian_from_rtp(
                radius[i], record["theta_eq_rad"], math.radians(record["phi_eq_deg"])
            )
    visible_root_segments = []

    def status_strip(points, color):
        # Display thickness is radial toward the projected planet, not normal
        # to a connector across a root gap. It is not a physical shell width.
        if not np.all(visible(points)):
            return
        xy = np.column_stack((points @ e1, points @ e2))
        distance = np.linalg.norm(xy, axis=1)
        if np.any(distance == 0):
            return
        offset = 0.06 * settings["a_RJ"] * xy / distance[:, None]
        polygon = np.vstack((xy - offset, (xy + offset)[::-1]))
        left.fill(
            polygon[:, 0],
            polygon[:, 1],
            facecolor=color,
            edgecolor="none",
            antialiased=False,
            zorder=5,
        )

    for i, j in segments:
        for a, b, k in ((0, 0.5, i), (0.5, 1, j)):
            p = coords[i] + np.array([a, b])[:, None] * (coords[j] - coords[i])
            v = visible(p)
            color = COLORS[records[k]["root_state"]]
            if np.all(v):
                visible_root_segments.append(p)
            status_strip(p, color)
            upper.plot(
                phi[i] + np.array([a, b]) * (phi[j] - phi[i]),
                radius[i] + np.array([a, b]) * (radius[j] - radius[i]),
                color=color,
                lw=1.0,
            )
    # Gray bridges locate gaps on the display, without asserting root geometry.
    gaps = unresolved_gap_segments(records, coords)
    for i, j in gaps:
        p = coords[[i, j]]
        v = visible(p)
        if np.all(v):
            visible_root_segments.append(p)
        status_strip(p, COLORS["UNRESOLVED"])
    # Only the nearer parts of each trajectory pass in front of the root arc.
    for particle in particle_traces or []:
        path = DATA / particle["trace_path"]
        color = particle["color"]
        with np.load(path, allow_pickle=False) as arrays:
            ts = arrays["time_s"]
            points = np.column_stack([arrays[f"{k}_RJ"] for k in "xyz"])
            events = arrays["mirror_event_time_s"]
        if not len(ts) or not np.all(np.isfinite(points)):
            raise ValueError(f"Empty/nonfinite trajectory: {path}")
        # Show actual final bounce-scale motion, not a connection to branch nodes.
        start = events[-3] if len(events) >= 3 else ts[0]
        points = points[ts >= start]
        front = visible(points)
        left.plot(
            np.where(front, points @ e1, np.nan),
            np.where(front, points @ e2, np.nan),
            color=color,
            ls="--",
            lw=1.15,
            zorder=4,
        )
        front &= trajectory_in_front(points, visible_root_segments, los, e1, e2)
        left.plot(
            np.where(front, points @ e1, np.nan),
            np.where(front, points @ e2, np.nan),
            color=color,
            ls="--",
            lw=1.15,
            zorder=6,
        )
        if particle.get("phase") == "plus" and np.any(front):
            # Indicate drift, not the alternating parallel bounce velocity.
            direction = 1 if particle["label"].startswith("Electron") else -1
            candidates = points[front]
            branch_y = coords[np.all(np.isfinite(coords), axis=1)] @ e2
            target_y = (
                (0.65 if direction > 0 else 0.78) * np.min(branch_y)
                if len(branch_y)
                else np.median(candidates @ e2)
            )
            anchor = candidates[np.argmin(abs(candidates @ e2 - target_y))]
            left.plot(
                anchor @ e1,
                anchor @ e2,
                marker=">" if direction > 0 else "<",
                ms=6,
                mfc=color,
                mec=color,
                mew=0,
                ls="none",
                zorder=8,
                transform=offset_copy(
                    left.transData, fig=left.figure, x=3 * direction, y=0, units="points"
                ),
            )
        final = particle.get("final_bounce", {})
        impact = final.get("impact_bracket")
        if impact:
            position = np.asarray(impact["before"]["xyz_RJ"])
            if visible(position[None, :])[0]:
                impact_display_top = max(impact_display_top, float(position @ e2) + 0.75)
                left.scatter(
                    position @ e1,
                    position @ e2,
                    s=17,
                    color=color,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=9,
                )
                if particle.get("phase") == "plus":
                    side = -1 if particle["label"].startswith("Electron") else 1
                    left.annotate(
                        "Impact",
                        (position @ e1, position @ e2),
                        xytext=(side * (settings["a_RJ"] + 0.55), position @ e2 + 0.55),
                        textcoords="data",
                        ha="left" if side > 0 else "right",
                        color="white",
                        arrowprops={"arrowstyle": "-", "color": "white", "lw": 0.5},
                        zorder=10,
                    )
    edges = sample_cells(phi, (phi[0], phi[-1]))
    for i, record in enumerate(records):
        for panel in (upper, lower):
            if record["root_state"] == "UNRESOLVED":
                panel.axvspan(
                    edges[i],
                    edges[i + 1],
                    facecolor=".91",
                    edgecolor=".70",
                    hatch="////",
                    lw=0,
                    zorder=0,
                )
        upper.axvspan(
            edges[i],
            edges[i + 1],
            ymin=0.92,
            ymax=0.965,
            color=COLORS[record["root_state"]],
            lw=0,
            zorder=5,
        )
    # Mirror endpoint height is distinct from minimum height anywhere on a leg.
    for hemisphere, color in (("north", "#3868aa"), ("south", "#c13f4d")):
        values = np.array(
            [
                next(
                    (
                        leg.get("mirror_clearance_RJ", np.nan)
                        for leg in r.get("formal_mirror_diagnostics", {}).get(
                            "legs", r.get("legs", [])
                        )
                        if leg.get("hemisphere") == hemisphere
                    ),
                    np.nan,
                )
                for r in records
            ],
            float,
        )
        finite_indices = np.flatnonzero(np.isfinite(values))
        for i, j in itertools.pairwise(finite_indices):
            if j == i + 1 and all(r["root_state"] != "UNRESOLVED" for r in records[i : j + 1]):
                lower.plot(phi[[i, j]], values[[i, j]], color=color, lw=0.8)
    lower.axhline(0, color=".25", lw=0.55)
    lower.set_yscale("symlog", linthresh=1.0e-3, linscale=0.5)
    lower.set_ylim(-0.4, 0.65)
    lower.set_yticks([-0.1, -0.001, 0, 0.001, 0.1])
    lower.set_yticklabels([r"$-10^{-1}$", r"$-10^{-3}$", "", r"$10^{-3}$", r"$10^{-1}$"])
    lower.yaxis.set_minor_locator(
        SymmetricalLogLocator(base=10, linthresh=1.0e-3, subs=np.arange(2, 10))
    )
    centered_dot_key(lower, [("Northern mirror", "#3868aa"), ("Southern mirror", "#c13f4d")])
    lower.set_ylabel(r"Mirror height ($R_J$)", labelpad=3)
    lower.set_xlabel(r"System III west longitude ($^\circ$)", labelpad=3)
    upper.set_ylabel(r"$r_{\rm eq}$ ($R_J$)", labelpad=3)
    centered_dot_key(
        upper, [("Trapped", COLORS["TRAPPED_ROOT"]), ("Loss cone", COLORS["LOSS_CONE_ROOT"])]
    )
    displayed_radii = list(radius[np.isfinite(radius)])
    for particle in particle_traces or []:
        displayed_radii += [
            r["r_eq_RJ"]
            for r in particle["records"]
            if r.get("seed_mapping_status") == "matched_field_geometry"
            and np.isfinite(r.get("r_eq_RJ", np.nan))
        ]
    lo, hi = (min(displayed_radii), max(displayed_radii)) if displayed_radii else (0.0, 1.0)
    span = max(hi - lo, 1.0e-3)
    upper.set_ylim(lo - 0.10 * span, hi + 0.30 * span)
    upper.tick_params(labelbottom=False)
    upper.set_xlim(phi[0] - 0.10, phi[-1] + 0.10)
    for panel in (upper, lower):
        panel.yaxis.tick_right()
        panel.yaxis.set_label_position("right")
        from matplotlib.ticker import MaxNLocator

        panel.xaxis.set_major_locator(MaxNLocator(nbins=4))
        panel.xaxis.set_minor_locator(MultipleLocator(1))
    box = left.get_position()
    aspect = (box.height * fig.get_figheight()) / (box.width * fig.get_figwidth())
    valid_coords = coords[np.all(np.isfinite(coords), axis=1)]
    if len(valid_coords) and np.all(valid_coords @ e2 < 0):
        # Keep the physical aspect and panel footprint while focusing on the
        # hemisphere containing the branch, including impact labels above it.
        depth = math.ceil(abs(np.min(valid_coords @ e2)) * 1.12 * 2) / 2
        extent = max(
            (depth + impact_display_top) / (2 * aspect), np.max(np.abs(valid_coords @ e1)) * 1.12
        )
        left.set_xlim(-extent, extent)
        left.set_ylim(impact_display_top - 2 * extent * aspect, impact_display_top)
    else:
        extent = (
            max(
                3,
                math.ceil(
                    max(
                        np.max(np.abs(valid_coords @ e1)),
                        np.max(np.abs(valid_coords @ e2)) / aspect,
                    )
                    * 1.05
                ),
            )
            if len(valid_coords)
            else 3
        )
        left.set_xlim(-extent, extent)
        left.set_ylim(-extent * aspect, extent * aspect)
    left.xaxis.set_major_locator(MultipleLocator(1))
    left.set_aspect("equal", adjustable="box")
    left.yaxis.set_major_locator(MultipleLocator(1))
    left.set_xlabel(r"Horizontal ($R_J$)")
    left.set_ylabel(r"Vertical ($R_J$)")
    handles = [
        Line2D([], [], color=COLORS[k], lw=PHYSICAL_BRANCH_LINEWIDTH, label=v)
        for k, v in (("TRAPPED_ROOT", "Trapped root"), ("LOSS_CONE_ROOT", "Loss-cone root"))
    ]
    handles += [
        Line2D(
            [],
            [],
            color=COLORS["UNRESOLVED"],
            lw=PHYSICAL_BRANCH_LINEWIDTH,
            label="Root unresolved",
        )
    ]
    if particle_traces:
        labels = {p["label"]: p["color"] for p in particle_traces}
        handles += [
            Line2D([], [], color=color, lw=1.15, ls="--", label=label)
            for label, color in labels.items()
        ]
        handles.append(
            Line2D(
                [],
                [],
                color="white",
                marker=">",
                ms=5.5,
                ls="none",
                markeredgewidth=0,
                label="Drift direction",
            )
        )
    legend_location = (
        "lower left" if len(valid_coords) and np.all(valid_coords @ e2 < 0) else "upper left"
    )
    left.legend(
        handles=handles,
        loc=legend_location,
        frameon=False,
        labelcolor="white",
        handlelength=1.4,
        labelspacing=0.15,
    )
    for i, panel in enumerate((left, upper, lower)):
        add_panel_label(panel, f"({chr(97 + i)})")
        if panel is upper:
            panel.yaxis.set_minor_locator(AutoMinorLocator(2))
        panel.grid(False)
        panel.tick_params(which="major", direction="in", width=0.55, length=3)
        panel.tick_params(which="minor", direction="in", width=0.45, length=1.7)
    style_paper_figure(fig)
    for axis in (left.xaxis, left.yaxis):
        axis.set_minor_locator(AutoMinorLocator(5))
        axis.set_zorder(100)
    left.tick_params(which="both", color="white", direction="in", left=True, right=True, bottom=True, top=False)

    fig.savefig(OUTPUT, dpi=300, facecolor="white")


context = json.loads((DATA / "transition.json").read_text())
render(context["records"], context["traces"], context["settings"])
