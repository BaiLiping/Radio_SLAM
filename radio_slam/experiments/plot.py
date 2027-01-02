"""Headless diagnostic figures. Reference values are optional and used only here."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#162e44"
BLUE = "#0075ad"
ORANGE = "#c04a16"
TEAL = "#007965"
PURPLE = "#6d43b5"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    ax.tick_params(colors="#455d73", labelsize=9, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(color="#e1e9ee", linewidth=0.8)
    ax.spines[:].set_visible(False)


def _line(ax, x, y, color, label):
    ax.plot(
        x,
        y,
        color=color,
        label=label,
        linewidth=1.9,
        marker="o" if len(x) < 10 else None,
        markersize=3,
    )


def _map(ax, config, estimates, reference):
    last = estimates[-1]
    _style(ax, f"Trajectory and map at frame {last.frame_id}")
    poses = np.stack([e.mean for e in estimates])
    _line(ax, poses[:, 0], poses[:, 1], BLUE, "Receiver")
    ax.scatter(*last.mean[:2], s=40, color=BLUE, zorder=4)
    if reference is not None:
        xy = np.stack([reference.states[e.frame_id][:2] for e in estimates])
        ax.plot(*xy.T, color=INK, label="True route", linewidth=1.3, linestyle=(0, (3, 2)))
    ax.scatter(*config.base_station[:2], c=INK, s=90, marker="^", label="Base station")
    for kind, marker, color, label in [
        ("VA", "s", ORANGE, "Virtual anchor"),
        ("SP", "o", TEAL, "Scatterer"),
    ]:
        locations = [t.best.state.mean[:2] for t in last.landmarks if t.best.kind == kind]
        if locations:
            ax.scatter(*np.stack(locations).T, marker=marker, color=color, s=55, label=label)
    if reference is not None:
        truth = np.vstack(list(reference.landmarks.values()))
        ax.scatter(
            *truth[:, :2].T,
            marker="+",
            color=INK,
            s=170,
            linewidth=1.1,
            label="True landmark",
            zorder=3,
        )
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World y (m)")
    ax.margins(0.09)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=9,
        columnspacing=1.0,
        handlelength=1.4,
        frameon=False,
    )


def plot_results(path, config, estimates, reference=None, metrics=None):
    """Plot estimates and errors for simulation, or observed filter diagnostics for replay."""
    fig = Figure(figsize=(12.2, 6.8), facecolor="white", dpi=150)
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.97,
        top=0.80,
        bottom=0.185,
        width_ratios=(1.03, 1),
        hspace=0.62,
        wspace=0.28,
    )
    route = fig.add_subplot(grid[:, 0])
    top, bottom = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    subtitle = (
        "Synthetic experiment"
        if reference is not None
        else ("2D measurement replay" if config.planar else "Measurement replay")
    )
    method = f"{config.filter_name.upper()}   /   {config.particles} particles"
    if config.filter_name == "bp-pf":
        method = f"BP-PF   /   {config.particles} UE particles   /   {config.bp_landmark_particles} per landmark type"
    if config.filter_name == "isam2":
        method = "GTSAM iSAM2   /   GNN association"
    if config.filter_name == "ba":
        method = "Offline bundle adjustment   /   GTSAM   /   GNN association"
    fig.text(0.067, 0.928, "Radio SLAM", fontsize=22, weight="bold", color=INK)
    fig.text(
        0.069,
        0.879,
        f"{subtitle}   /   {method}   /   {len(estimates)} scans",
        fontsize=11,
        color="#455d73",
    )
    _map(route, config, estimates, reference)
    frames = [e.frame_id for e in estimates]
    if metrics is not None:
        position = np.array([r["position_m"] for r in metrics])
        _style(top, "Receiver error (m)")
        _line(top, frames, position, BLUE, "Position")
        _line(top, frames, [r["height_m"] for r in metrics], TEAL, "Height")
        _line(top, frames, [r["clock_m"] for r in metrics], PURPLE, "Clock bias")
        _style(bottom, "3D GOSPA (m)")
        _line(bottom, frames, [r["va_gospa_m"] for r in metrics], ORANGE, "Virtual anchors")
        _line(bottom, frames, [r["sp_gospa_m"] for r in metrics], TEAL, "Scatterers")
        fig.text(
            0.968,
            0.896,
            f"Position RMSE   {np.sqrt(np.mean(position**2)):.2f} m",
            fontsize=13,
            color=BLUE,
            weight="bold",
            ha="right",
        )
    else:
        if config.filter_name in ("isam2", "ba"):
            _style(top, "Receiver uncertainty (m)")
            _line(
                top,
                frames,
                [
                    np.sqrt(np.trace(e.covariance[: config.dimensions, : config.dimensions]))
                    for e in estimates
                ],
                BLUE,
                "Position",
            )
            if not config.planar:
                _line(
                    top,
                    frames,
                    [np.sqrt(e.covariance[2, 2]) for e in estimates],
                    TEAL,
                    "Height",
                )
        else:
            _style(top, "Particle ESS")
            _line(
                top,
                frames,
                [e.effective_particles for e in estimates],
                BLUE,
                "Before resampling",
            )
            top.axhline(
                config.resample_ratio * config.particles,
                color=INK,
                lw=1.2,
                ls="--",
                label="Threshold",
            )
        _style(bottom, "Landmark count")
        for kind, color, label in [
            ("VA", ORANGE, "Virtual anchors"),
            ("SP", TEAL, "Scatterers"),
        ]:
            counts = [sum(t.best.kind == kind for t in e.landmarks) for e in estimates]
            _line(bottom, frames, counts, color, label)
            if kind == "SP":
                bottom.lines[-1].set_linestyle("--")
        bottom.yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (top, bottom):
        tick_index = np.linspace(0, len(frames) - 1, min(len(frames), 7), dtype=int)
        ax.set_xticks(np.asarray(frames)[tick_index])
        ax.margins(x=0.015, y=0.12)
        ax.set_ylim(bottom=0)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.035),
            borderaxespad=0,
            frameon=False,
            fontsize=9,
            ncol=3,
            handlelength=1.4,
            columnspacing=1.1,
        )
    bottom.set_xlabel("Source frame")
    fig.savefig(path)


def plot_direct(path, config, result, truth=None):
    """Show the two-anchor map and receiver track at their own spatial scales."""
    fig = Figure(figsize=(12, 5), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    route, local = fig.subplots(1, 2)
    fig.suptitle(
        f"Direct-SLAM    /    {config.bandwidth_mhz} MHz    /    Model {config.intensity_model}    /    {len(result.states)} frames",
        color=INK,
        fontsize=15,
        fontweight="bold",
    )
    _style(route, "Physical and virtual anchors")
    _style(local, "Receiver trajectory")
    for ax in (route, local):
        _line(ax, *result.states[:, :2].T, BLUE, "Receiver")
        ax.scatter(*result.states[-1, :2], color=BLUE, zorder=4, s=22)
        ax.set_xlabel("World x (m)")
        ax.set_ylabel("World y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.1)
    if truth is not None:
        local.plot(*truth.T, color=INK, ls="--", label="True route")
    for pa, (point, color) in enumerate(zip(config.anchors_m, [ORANGE, TEAL], strict=True), 1):
        route.scatter(*point, color=color, marker="^", s=70, label=f"Anchor {pa}")
        rows = result.anchors
        va = rows[(rows[:, 0] == len(result.states)) & (rows[:, 1] == pa), 2:4]
        if len(va):
            route.scatter(
                *va.T, marker="s", facecolors="none", edgecolors=color, s=50, label=f"VA {pa}"
            )
    for ax in (route, local):
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9
        )
    fig.savefig(path)
