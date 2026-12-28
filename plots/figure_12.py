"""Figure 12. Opposite transfers between two magnetic wells at Jupiter."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "well_crossings.npz"
OUTPUT = HERE / "figure_12.pdf"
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
            "lines.markerfacecolor": "white",
            "lines.markeredgecolor": "black",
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


def style_planet_ticks(ax: Any) -> None:
    """Keep white tick marks above the disk and trajectories, with black labels outside."""
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(AutoMinorLocator(5))
        axis.set_zorder(100)
    ax.tick_params(which="both", color="white", direction="in",
                   left=True, right=True, bottom=True, top=False)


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


def draw_planet(ax, los, e1, e2, a, c, *, label_grid=False, grid_step_deg=30,
                planetocentric_grid=False):
    # Ray/ellipsoid intersections give the physical oblate limb and occlusion.
    axes = np.array([a, a, c])
    A = np.sum((los / axes) ** 2)
    basis = np.stack([e1, e2])
    transform = np.linalg.cholesky((basis * axes ** 2) @ basis.T)
    angle = np.linspace(0, 2 * np.pi, 721)
    limb = transform @ np.stack([np.cos(angle), np.sin(angle)])
    ax.fill(limb[0], limb[1], color="black", zorder=2)
    ax.plot(limb[0], limb[1], color=".65", lw=.8, zorder=3)
    for latitude in range(-90 + grid_step_deg, 90, grid_step_deg):
        longitude = np.linspace(0, 2 * np.pi, 721)
        lat = np.radians(latitude)
        xyz = np.column_stack([a * np.cos(lat) * np.cos(longitude), a * np.cos(lat) * np.sin(longitude), np.full_like(longitude, c * np.sin(lat))])
        if label_grid or planetocentric_grid:
            # Use planetocentric latitude for labeled views and their close-ups.
            radius = 1 / np.sqrt((np.cos(lat)/a)**2 + (np.sin(lat)/c)**2)
            xyz = radius * np.column_stack([np.cos(lat)*np.cos(longitude), np.cos(lat)*np.sin(longitude), np.full_like(longitude,np.sin(lat))])
        front = (xyz / axes ** 2) @ los <= 0
        ax.plot(np.where(front, xyz @ e1, np.nan), np.where(front, xyz @ e2, np.nan), color="white", alpha=.45, lw=.4, zorder=3)
        if label_grid and latitude != 0 and np.any(front):
            indices = np.flatnonzero(front)
            i = indices[np.argmax((xyz @ e1)[indices])]
            ax.annotate(rf"${latitude}^\circ$",(xyz[i]@e1,xyz[i]@e2),xytext=(4,0),
                        textcoords="offset points",color="white",ha="left",va="center",
                        bbox=dict(facecolor="black",edgecolor="none",pad=.4),zorder=20)
    observer_west = np.degrees(np.arctan2(los[1],-los[0])) % 360
    for longitude in np.arange(0, 360, grid_step_deg):
        lat = np.linspace(-np.pi / 2, np.pi / 2, 361)
        lon = np.radians(longitude)
        xyz = np.column_stack([a * np.cos(lat) * np.cos(lon), a * np.cos(lat) * np.sin(lon), c * np.sin(lat)])
        front = (xyz / axes ** 2) @ los <= 0
        ax.plot(np.where(front, xyz @ e1, np.nan), np.where(front, xyz @ e2, np.nan), color="white", alpha=.45, lw=.4, zorder=3)
        west = (-longitude) % 360
        separation = (west-observer_west+180) % 360-180
        if label_grid and abs(separation) <= 45 and np.any(front):
            label_lat = np.radians(30. if los[2] < 0 else -30.)
            radius = 1 / np.sqrt((np.cos(label_lat)/a)**2 + (np.sin(label_lat)/c)**2)
            anchor = radius*np.array([np.cos(label_lat)*np.cos(lon),np.cos(label_lat)*np.sin(lon),np.sin(label_lat)])
            if (anchor/axes**2)@los > 0:
                continue
            position = (anchor@e1,anchor@e2)
            offset = (0,-5) if abs(separation)<=15 else (5*np.sign(position[0]),-5)
            ax.annotate(rf"${west}^\circ$W",position,xytext=offset,
                        textcoords="offset points",color="white",ha="center",va="top",
                        bbox=dict(facecolor="black",edgecolor="none",pad=.4),
                        arrowprops=dict(arrowstyle="-",color=".7",lw=.4),zorder=20)

    def visible(xyz):
        xyz = np.asarray(xyz)
        plane = (xyz @ e1)[:, None] * e1 + (xyz @ e2)[:, None] * e2
        B = 2 * np.sum(plane * los / axes ** 2, axis=1)
        C = np.sum((plane / axes) ** 2, axis=1) - 1
        disc = B * B - 4 * A * C
        front = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
        return (disc < 0) | (xyz @ los <= front + 1e-8)
    return visible


WELLS = {"outer": plt.cm.Spectral(.95), "inner": plt.cm.Spectral(.05)}
CONTINUATION = (0, (2.5, 1.35))
PARTICLES = {"electron": "#9c179e", "proton": "#ed7953"}


def group(data, name):
    prefix = name + "_"
    return {k[len(prefix):]: v.item() if v.ndim == 0 else v
            for k, v in data.items() if k.startswith(prefix)}


def plot_passage(zoom, project, species, color, event):
    orbit = event["segment"] @ project
    spot = event["position"] @ project
    from_outer = event["origin"] == "outer"
    sign = 1 if from_outer else -1
    zoom.plot(*orbit.T, color=color, lw=1.25, zorder=9)
    # Orient each arrow along the outgoing, freely integrated trajectory.
    arrow_y = spot[1] + (.029 if from_outer else -.052)
    j = np.argmin(abs(orbit[:, 1] - arrow_y))
    bearing = np.degrees(np.arctan2(*(orbit[j+1]-orbit[j-1])[::-1])) - 90
    zoom.plot(*orbit[j], marker=(3, 0, bearing), ms=7, mfc=color, mec="none", mew=0, zorder=10)
    symbol = {"electron": r"e^-", "proton": r"{\rm H}^+"}[species]
    zoom.annotate("1 MeV $%s$" % symbol, orbit[j], xytext=(sign*6, 0), textcoords="offset points",
                  ha="left" if from_outer else "right", va="center", color="white",
                  zorder=11, bbox=dict(facecolor="black", edgecolor="none", pad=.6))


def electron_profile(panel, event):
    def sp(distance):
        return np.interp(distance, event["s"], event["B_G"])

    bm = event["bm"]
    first, last = event["first"], event["last"]
    peak = event["edges"][2]
    gap = sp(peak) - bm
    inset = panel.inset_axes([.625, .24, .34, .36])
    for ax, xlim, ylim, dx, dy in (
            (panel, (-.205, .105), (-8.5, 2.6), .05, 2.),
            (inset, (-.012, .068), (-.18, .135), .03, .1)):
        ax.set(xlim=xlim, ylim=ylim)
        ax.xaxis.set_major_locator(MultipleLocator(dx))
        ax.yaxis.set_major_locator(MultipleLocator(dy))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="both", right=True, top=False, direction="in", pad=2)
        ax.axhline(0, color=".35", ls=":", lw=.8)
        for a, b, ink in ((peak + xlim[0], first, ".25"),
                          (first, peak, WELLS["inner"]),
                          (peak, last, WELLS["outer"]),
                          (last, peak + xlim[1], ".25")):
            a, b = max(a, peak + xlim[0]), min(b, peak + xlim[1])
            if a >= b:
                continue
            s = np.linspace(a, b, 501)
            delta = (sp(s) - bm) * 1000
            ax.plot(s - peak, delta, color=ink, lw=1.45)
            if ax is panel and ink == WELLS["inner"]:
                # Center the label at its own height, not above the asymmetric minimum.
                y = -2.8
                i = np.argmin(delta)
                left = np.interp(y, delta[i::-1], s[i::-1])
                right = np.interp(y, delta[i:], s[i:])
                panel.text((left + right)/2 - peak, y, "Inner well", ha="center", va="center")
            if first <= a and b <= last:
                ax.fill_between(s - peak, delta, 0, color=ink, alpha=.15, lw=0)
    panel.set_xlabel(r"$s-s_{\rm peak}$ ($R_J$)", labelpad=3)
    panel.set_ylabel(r"$B(s)-B_m$ (mG)", labelpad=2)
    panel.set_title(r"(c) e$^-$", loc="left", pad=4)
    panel.set_title(r"$%.3f^\circ$W,  $K/K_{\rm ref}:\ %.2f\,\rightarrow\,%.2f$" %
                    (event["west"], event["before"], event["after"]), loc="right", pad=4)
    panel.annotate(r"$B_{\rm peak}-B_m\,=\,%.3f\,\mu$G" % (gap*1e6),
                   (0, gap*1e3), xytext=(-9, 5), textcoords="offset points",
                   ha="center", va="bottom")
    inset.text(.42, .82, "Outer well", transform=inset.transAxes, ha="center", va="center")


def figure(data):
    selected, lines = data["selected"], data["lines"]
    sides = {name: group(data, name) for name in WELLS}
    apply_paper_rcparams(plt)
    fig = plt.figure(figsize=(AAS_TWO_COLUMN_WIDTH_IN, 3.6), constrained_layout=False)
    ax = fig.add_axes([.057, .135, .416, .793])
    zoom = fig.add_axes([.56, .595, .423, .333])
    panel_c = fig.add_axes([.56, .135, .423, .302])
    los, e1, e2 = projection_basis(np.deg2rad(262.), sub_obs_lat_deg=60.)
    project = np.stack([e1, e2], axis=1)
    label_box = dict(facecolor="black", edgecolor="none", pad=.6)
    for panel, letter, box, step in [
            (ax, "a", (-1.65, 1.56, -1.42, 1.68), .5),
            (zoom, "b", (-.453, .454, -1.065, -.703), .1)]:
        panel.set_facecolor("black")
        panel.set_xlim(*box[:2])
        panel.set_ylim(*box[2:])
        panel.set_aspect("equal")
        style_planet_ticks(panel)
        panel.tick_params(which="both", pad=3)
        panel.xaxis.set_major_locator(MultipleLocator(step))
        panel.yaxis.set_major_locator(MultipleLocator(1. if panel is ax else .1))
        panel.set_xlabel(r"Horizontal ($R_J$)", labelpad=3)
        panel.set_ylabel(r"Vertical ($R_J$)", labelpad=2)
        panel.set_title(f"({letter})", loc="left", color="black", pad=4)
        panel.xaxis.set_minor_locator(AutoMinorLocator(2))
        if panel is zoom:
            panel.tick_params(axis="both", which="both", color="black", direction="out", pad=2)
            panel.yaxis.set_minor_locator(AutoMinorLocator(2))
        visible = draw_planet(panel, los, e1, e2, *data["axes_RJ"],
                              label_grid=panel is ax, grid_step_deg=5 if panel is zoom else 30,
                              planetocentric_grid=True)
    # Break the circular selection between the two different wells.
    start = sides["inner"]["join"]
    ring = np.roll(selected, -start, axis=0)
    sky = ring @ project
    sky[~visible(ring)] = np.nan
    for line in lines:
        if visible(line).all():
            ax.plot(*(line @ project).T, color="#65d2ec", lw=.8, zorder=4)
    for panel in (ax, zoom):
        panel.plot(*sky.T, color="#65d2ec", lw=1.3, zorder=5)
    ax.add_patch(Rectangle((zoom.get_xlim()[0], zoom.get_ylim()[0]),
                           np.ptp(zoom.get_xlim()), np.ptp(zoom.get_ylim()),
                           facecolor="none", edgecolor="white", lw=.7, zorder=10))
    for name, col in WELLS.items():
        side = sides[name]
        eq = side["eq"] @ project
        arcs = side["arcs"] @ project
        idx = side["index"]
        for panel in (ax, zoom):
            panel.plot(*eq[:idx+1].T, color=col, lw=1.65, zorder=7)
            panel.plot(*eq[idx:].T, color=col, lw=1.5, ls=CONTINUATION, zorder=7)
        ribbon = np.vstack([arcs[:, 0], arcs[::-1, -1]])
        zoom.fill(*ribbon.T, fc=col, alpha=.32, lw=0, zorder=4)
        for i in range(len(arcs)):
            if i < idx and abs(side["west"][i]*2-round(side["west"][i]*2)) < 1e-6:
                zoom.plot(*arcs[i].T, color=col, lw=.75, zorder=5)
        zoom.plot(*arcs[-1].T, color=col, lw=.8, zorder=5)
        zoom.annotate(r"$%.5f^\circ$W" % side["west"][-1], eq[-1],
                      xytext=(6, 0) if name == "outer" else (-6, 0), textcoords="offset points",
                      ha="left" if name == "outer" else "right", va="center", color="white",
                      bbox=label_box, zorder=11)
    ax.legend(handles=[
        Line2D([], [], c="#65d2ec", lw=1.3, label="Selected roots"),
        Line2D([], [], c="white", lw=1.3, ls=CONTINUATION, label="Continuation")],
        loc="lower left", frameon=False, ncol=2, labelcolor="white",
        columnspacing=1., handlelength=1.8, handletextpad=.4)
    zoom.legend(handles=[Line2D([], [], c=col, lw=1.7, label=name.title()+" well")
                         for name, col in WELLS.items()],
                loc="upper right", handlelength=1.1, handletextpad=.35, labelspacing=.25,
                labelcolor="white", frameon=True, facecolor="black", edgecolor="none",
                framealpha=1., borderpad=.12)
    for species, color in PARTICLES.items():
        event = group(data, species)
        plot_passage(zoom, project, species, color, event)
        if species == "electron":
            electron_profile(panel_c, event)
    return fig


if __name__ == "__main__":
    with np.load(DATA, allow_pickle=False) as archive:
        fig = figure(dict(archive))
    fig.savefig(OUTPUT, metadata={
        "Title": "Electron and proton transfers between the r1p2_a89 bounce wells",
        "Subject": "View from 262 W, 60 N. Labels in (b) give the System III west longitude "
                   "of each rotational-equator crossing. Dashed curves follow independent "
                   "continuations of the selected solutions. Magenta and orange show the "
                   "crossing half bounces of a 1 MeV electron and proton. Panel (c) shows "
                   "the electron's field profile at the barrier and its initial and final K ratios.",
    })
    plt.close(fig)
