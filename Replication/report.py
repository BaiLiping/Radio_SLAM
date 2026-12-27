"""Publish the recorded public-engine comparison as figures and a PDF."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .run import CAP10, EK, GNN, OUTPUT, RBP
from .summarize import LABELS, TABLE_II, collect, paired, per_trial, reference, serial

INK, GRAY, LINE = "#132d41", "#486076", "#dce6ee"
BLUE, GREEN, RUST, PURPLE = "#145db8", "#00735f", "#b74717", "#74439d"
COLOR = {RBP: BLUE, GNN: RUST, CAP10: GREEN, EK[0]: GREEN, EK[1]: RUST, EK[2]: PURPLE}
T = np.arange(1, 41)
PAPER = "https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page="
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Lato", "DejaVu Sans"],
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LINE,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def text(f, x, y, s, size=11, color=INK, bold=False, right=False, **kw):
    f.text(
        x,
        y,
        s,
        ha="right" if right else "left",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        **kw,
    )


def rule(f, y):
    f.add_artist(Line2D([0.06, 0.94], [y, y], color=LINE, lw=0.8))


def page(i, section, title, sub, ref=12):
    f = plt.figure(figsize=(12, 8.5))
    text(f, 0.06, 0.944, "RADIO SLAM     /     " + section.upper(), 10, BLUE, True)
    text(f, 0.94, 0.944, f"0{i}    /    04", 10, GRAY, True, True)
    text(f, 0.06, 0.88, title, 23, INK, True)
    text(f, 0.06, 0.834, sub, 11, GRAY)
    rule(f, 0.069)
    text(
        f,
        0.06,
        0.033,
        "Ge et al. (2022)   •   IEEE JSAC 40(7), 2179–2192   ↗",
        9.5,
        BLUE,
        url=PAPER + str(ref),
    )
    text(
        f, 0.94, 0.033, "Radio_SLAM   /   RFS_Filters   /   Python 3.12", 9.5, GRAY, right=True
    )
    return f


def table(f, y, xs, header, rows, dy=0.044):
    for i, (x, v) in enumerate(zip(xs, header, strict=True)):
        text(f, x, y, v, 9.7, GRAY, True, i > 0)
    for i, (label, color, *values) in enumerate(rows):
        yp = y - (i + 1) * dy
        rule(f, yp + dy * 0.68)
        text(f, xs[0], yp, label, 10.4, color, True)
        for x, v in zip(xs[1:], values, strict=True):
            text(f, x, yp, v, 10.5, INK, right=True)


def axes(f, box, title):
    ax = f.add_axes(box)
    ax.set_title(title, loc="left", weight="bold", fontsize=11.4, pad=10)
    ax.grid(axis="y", color=LINE, lw=0.7)
    return ax


def accuracy(runs):
    bars, curves = reference()
    f = page(
        1,
        "Section VII reconstruction",
        "Public filters fell short of the published accuracy",
        "One 40-step lap per trial, with a known base station, four virtual anchors (VAs) and four scattering points (SPs).",
    )
    for j, (col, title) in enumerate(
        [(8, "VA GOSPA (m)"), (9, "SP GOSPA (m)"), (5, "Position MAE (m)")]
    ):
        a = axes(f, [0.09 + j * 0.3, 0.505, 0.245, 0.201], title)
        a.set_yscale("log")
        a.plot(
            T,
            runs[RBP][:, :, col].mean(0),
            color=BLUE,
            lw=2,
            label="Radio_SLAM, 2,000 particles",
        )
        a.plot(T, curves[RBP][:, j], color=RUST, lw=1.8, ls="--", label="Paper, RBP-PMBM")
        a.set_xlim(1, 40)
        a.set_xticks([1, 10, 20, 30, 40])
        a.set_xlabel("Update", color=GRAY, fontsize=9)
        a.yaxis.set_major_locator(
            FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
        )
        a.yaxis.set_minor_locator(NullLocator())
        a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    f.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.777),
        ncol=2,
        frameon=False,
    )
    text(f, 0.06, 0.42, "Each pair shows published / local error", 13, INK, True)
    text(f, 0.94, 0.42, "Published values estimated from Figures 5–8", 10, GRAY, right=True)
    rows = []
    for m in [RBP, *EK]:
        x = runs[m]
        local = np.r_[per_trial(x).mean(0), x[:, -1, 8:10].mean(0)]
        target = np.r_[bars[m], curves[m][-1, :2]]
        rows.append(
            (
                LABELS[m],
                COLOR[m],
                f"{len(x):,}",
                *[f"{u:.3f} / {v:.3f}" for u, v in zip(target, local, strict=True)],
            )
        )
    table(
        f,
        0.372,
        [0.064, 0.283, 0.413, 0.531, 0.638, 0.79, 0.935],
        [
            "Filter",
            "Trials",
            "Position (m)",
            "Yaw (°)",
            "Bias (m)",
            "VA at 40 (m)",
            "SP at 40 (m)",
        ],
        rows,
    )
    text(
        f,
        0.06,
        0.156,
        "Position, heading and clock bias use RMSE across updates, averaged across trials. Landmark errors use 3D GOSPA at update 40.",
        10.2,
        GRAY,
    )
    text(
        f,
        0.06,
        0.122,
        "The particle filter is the public implementation. The EK variants use public RFS engines with a joint radio measurement adapter.",
        10.2,
        GRAY,
    )
    text(
        f,
        0.06,
        0.092,
        "The signal model uses a joint channel Fisher matrix. The exact pilot and receiver settings are unavailable. See page 4.",
        10.2,
        GRAY,
    )
    return f


def comparisons(runs):
    f = page(
        2,
        "Matched inputs",
        "One hypothesis versus multiple hypotheses",
        "The particle methods use 2,000 particles and the same random seeds. Each EK method uses the same 1,000 input sequences.",
    )
    ax = axes(f, [0.087, 0.515, 0.385, 0.196], "Position RMSE by trial (m)")
    bx = axes(f, [0.548, 0.515, 0.388, 0.196], "Mean hypotheses per particle by update")
    for j, m in enumerate((GNN, CAP10, RBP)):
        x = runs[m]
        ax.scatter(
            np.arange(1, 11) + (j - 1) * 0.16,
            per_trial(x)[:, 0],
            marker=["o", "s", "D"][j],
            color=COLOR[m],
            s=22,
        )
        bx.plot(
            T,
            x[:, :, 12].mean(0),
            color=COLOR[m],
            lw=1.8,
            label=LABELS[m],
            ls=[":", "--", "-"][j],
        )
    ax.set_xticks(np.arange(1, 11))
    ax.set_ylim(bottom=0)
    bx.set_xlim(1, 40)
    bx.set_xticks([1, 10, 20, 30, 40])
    f.legend(
        *bx.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.783),
        ncol=3,
        frameon=False,
    )
    rows = []
    for m in (GNN, CAP10, RBP, EK[1], EK[0], EK[2]):
        x = runs[m]
        v = per_trial(x)[:, 0]
        rows.append(
            (
                LABELS[m],
                COLOR[m],
                f"{np.mean(v):.4f}",
                f"{np.median(v):.4f}",
                f"{sum(v > 1)} / {len(x):,}",
                f"{np.mean(x[:, :, 12]):.2f}",
                f"{np.median(x[:, :, 13]):.2f}" if m not in EK else "—",
            )
        )
    table(
        f,
        0.43,
        [0.065, 0.375, 0.511, 0.65, 0.79, 0.934],
        [
            "Method",
            "Mean RMSE (m)",
            "Median (m)",
            "Trials > 1 m",
            "Mean histories",
            "Median ESS",
        ],
        rows,
        0.037,
    )
    avg, lo, hi, _, _ = paired(runs[GNN], runs[RBP])
    text(
        f,
        0.06,
        0.16,
        f"GNN-PMB minus PMBM (20) averaged {avg:+.3f} m position RMSE. The paired 95% t interval was [{lo:+.3f}, {hi:+.3f}] m with ten trials.",
        10.4,
    )
    text(
        f,
        0.06,
        0.125,
        "ESS is the effective particle count before resampling. A value near one means almost all weight went to a single particle.",
        10.4,
    )
    text(
        f,
        0.06,
        0.092,
        "GNN-PMB keeps one history per particle. EK-PMB at γ = 1 makes a single assignment for one Gaussian vehicle estimate.",
        10.4,
    )
    return f


def controls(results):
    f = page(
        3,
        "Sensitivity checks",
        "Which inputs changed the result?",
        "The controls are separate experiments. Only the first row uses the complete primary configuration.",
    )
    rows = []
    for code, label in [
        ("joint", "Joint channel FIM"),
        ("isolated", "Isolated paths"),
        ("fixed", "Fixed measurement noise"),
        ("source", "MATLAB noise scales"),
        ("literal", "Literal mass, default thinning"),
        ("matlab", "Archived MATLAB inputs"),
    ]:
        x = results[code][RBP]
        rows.append(
            (
                label,
                BLUE if code == "joint" else INK,
                f"{per_trial(x)[:, 0].mean():.3f}",
                f"{np.median(x[:, :, 13]):.2f}",
                *[f"{v:.3f}" for v in x[:, -1, 8:10].mean(0)],
                f"{np.sum((x[:, -1, 10:12] == 4).all(1))} / 10",
            )
        )
    text(f, 0.06, 0.77, "Public RBP-PMBM with 2,000 particles", 13, INK, True)
    table(
        f,
        0.724,
        [0.065, 0.448, 0.564, 0.67, 0.78, 0.935],
        [
            "Input and settings",
            "Position (m)",
            "Median ESS",
            "VA (m)",
            "SP (m)",
            "Both counts = 4",
        ],
        rows,
        0.039,
    )
    text(
        f,
        0.06,
        0.445,
        "Position is mean trial RMSE. Map columns use the last update. The primary run also changes the Poisson settings and map reduction.",
        10.2,
        GRAY,
    )
    text(
        f,
        0.06,
        0.408,
        "The archive contains the same 400 scans used in our earlier MATLAB particle experiment. The public code gets no trajectory labels.",
        10.2,
        GRAY,
    )
    text(
        f, 0.06, 0.345, "EK position RMSE across 1,000 trials per configuration", 13, INK, True
    )
    rows = []
    for code, label in [
        ("joint", "Joint channel FIM"),
        ("isolated", "Isolated paths"),
        ("fixed", "Fixed measurement noise"),
    ]:
        data = [per_trial(results[code][m])[:, 0] for m in EK]
        rows.append(
            (
                label,
                INK,
                *[f"{np.mean(v):.4f}" for v in data],
                f"{np.sum(np.ptp(data, axis=0) < 0.001):,} / 1,000",
            )
        )
    table(
        f,
        0.302,
        [0.065, 0.426, 0.579, 0.752, 0.935],
        ["Setup", "PMB γ=10 (m)", "PMB γ=1 (m)", "PMBM γ=10 (m)", "All within 1 mm"],
        rows,
        0.042,
    )
    text(
        f,
        0.06,
        0.13,
        "All trials contribute to the mean, including large errors. The last column compares three within-trial RMSE values on matched data.",
        10.2,
        GRAY,
    )
    text(
        f,
        0.06,
        0.096,
        "The isolated and fixed controls share the motion, detection and clutter draws. Only the measurement noise model changes between them.",
        10.2,
        GRAY,
    )
    return f


def timing(times):
    f = page(
        4,
        "Runtime and scope",
        "How the timing comparison was made",
        "One 40-scan input, seed 529032. Local numbers are elapsed milliseconds per scan on one Intel Core i9-12900HX CPU core.",
        13,
    )
    rows = []
    for m in (RBP, CAP10, GNN, *EK):
        target = f"{TABLE_II[m]:,.1f}" if m in TABLE_II else "—"
        rows.append(
            (
                LABELS[m],
                COLOR[m],
                f"{times[m]:,.2f}",
                target,
                f"{times[RBP] / times[m]:,.2f}×",
                "1" if m in PARTICLE_METHODS else "3",
            )
        )
    table(
        f,
        0.751,
        [0.065, 0.436, 0.565, 0.776, 0.934],
        ["Method", "Python (ms)", "Paper (ms)", "RBP time / local time", "Replays"],
        rows,
        0.04,
    )
    text(
        f,
        0.06,
        0.467,
        "Local timers include the public step, map readout, merging and any resampling. Simulation, scoring, warm-up and disk writes are excluded.",
        10.2,
        GRAY,
    )
    text(
        f,
        0.06,
        0.433,
        "Table II reports MATLAB prediction plus update on a 2019 MacBook Pro. Its approximately 5,000× claim uses EK-PMB γ = 10.",
        10.2,
        GRAY,
    )
    text(f, 0.06, 0.368, "What matches Section VII", 13, INK, True)
    text(
        f,
        0.06,
        0.326,
        "The base station, four reflectors, four scatterers, 22.22 m/s speed, π/10 rad/s turn rate, 0.5 s interval and stated prior and process",
        10.6,
    )
    text(
        f,
        0.06,
        0.294,
        "variances follow the paper. Visible paths are detected with probability 0.9. The SP radius is 50 m. The expected clutter count is one.",
        10.6,
    )
    text(f, 0.06, 0.231, "What remains uncertain", 13, INK, True)
    text(
        f,
        0.06,
        0.191,
        "The joint 28 GHz channel model uses 64 transmit and 16 receive antennas, 16 symbols and 64 tones across 200 MHz. We assumed",
        10.6,
    )
    text(
        f,
        0.06,
        0.159,
        "random-phase pilot beams, horizontal arrays, digital reception and independent draws from per-path marginal covariance blocks.",
        10.6,
    )
    text(
        f,
        0.06,
        0.127,
        "The particle engine uses a Gaussian spatial prior and linearized updates. The gate of 50 merges nearby components for readout only.",
        10.6,
    )
    text(
        f,
        0.06,
        0.095,
        "The exact beam schedule, original EK software and merge convention were unavailable. See Replication/README.md for the full audit.",
        10.6,
    )
    return f


PARTICLE_METHODS = (GNN, CAP10, RBP)


def main():
    results = collect()
    times = serial()
    pages = [
        accuracy(results["joint"]),
        comparisons(results["joint"]),
        controls(results),
        timing(times),
    ]
    with PdfPages(
        OUTPUT / "comparison.pdf", metadata={"Title": "Radio SLAM with public RFS engines"}
    ) as pdf:
        for i, fig in enumerate(pages, 1):
            fig.canvas.draw()
            for item in fig.texts:
                box = item.get_window_extent().transformed(fig.transFigure.inverted())
                if box.x1 > 0.955 or box.x0 < 0.04:
                    print(f"Check page {i} text ending at {box.x1:.3f}: {item.get_text()}")
            if i <= 2:
                fig.savefig(OUTPUT / ("accuracy.png" if i == 1 else "hypotheses.png"), dpi=145)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
