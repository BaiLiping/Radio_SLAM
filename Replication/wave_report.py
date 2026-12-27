"""Generate the environment audit and paired comparison with the earlier generator."""

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .environment import DATA
from .report import (
    BLUE,
    COLOR,
    GRAY,
    GREEN,
    INK,
    PURPLE,
    RUST,
    T,
    axes,
    page,
    plt,
    table,
    text,
)
from .run import CAP10, EK, GNN, RBP
from .summarize import (
    LABELS,
    TABLE_II,
    WORKLOADS,
    collect,
    paired,
    per_trial,
    read_results,
    reference,
    save_csv,
    serial,
)
from .verify_waveform import WORKLOAD
from .waveform import BS, INITIAL, SP, VA

ORDER = (RBP, *EK, GNN, CAP10)


def environment():
    with np.load(DATA / "truth.npz") as f:
        truth = f["states"]
    with np.load(DATA / "pilot_example.npz") as f:
        y = f["received"]
    with np.load(DATA / "diagnostics.npz") as f:
        a = f["audit"]
    fig = page(
        1,
        "Environment",
        "A simulated 28 GHz downlink on a single lap",
        "One shared set of 40,000 scans from 1,000 trajectories. Each scan starts with 64 subcarriers, 16 symbols and 16 receive channels.",
        11,
    )
    left = axes(fig, [0.078, 0.382, 0.37, 0.391], "Walls and first ten paths (m)")
    left.add_patch(Rectangle((-100, -100), 200, 200, facecolor="#f4f8fc", edgecolor=GRAY, lw=1))
    for k in range(10):
        pos = np.vstack((INITIAL, truth[k]))
        left.plot(
            pos[:, 0], pos[:, 1], lw=0.95 if k else 2, color=BLUE, alpha=0.27 if k else 0.95
        )
    left.scatter(*BS[:2], marker="^", s=62, color=INK, label="Base station", zorder=4)
    left.scatter(*SP[:, :2].T, marker="o", s=36, color=RUST, label="Scatterers", zorder=4)
    left.scatter(
        *VA[:, :2].T, marker="D", s=32, color=PURPLE, label="Virtual anchors", zorder=4
    )
    left.set(
        xlim=(-225, 225),
        ylim=(-225, 225),
        aspect="equal",
        xticks=[-200, -100, 0, 100, 200],
        yticks=[-200, -100, 0, 100, 200],
    )
    left.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.09),
        frameon=False,
        fontsize=8.5,
        columnspacing=0.7,
        handletextpad=0.1,
    )
    right = axes(
        fig, [0.53, 0.443, 0.39, 0.33], "Received pilot power relative to mean noise (dB)"
    )
    thermal = np.sum(abs(y) ** 2, axis=2) / y.shape[2]
    from .channel import N0

    im = right.imshow(
        10 * np.log10(thermal.T / (2 * N0)),
        origin="lower",
        cmap="viridis",
        aspect="auto",
        extent=(0.5, 64.5, 0.5, 16.5),
    )
    right.set(
        xticks=[1, 16, 32, 48, 64],
        yticks=[1, 4, 8, 12, 16],
        xlabel="Subcarrier",
        ylabel="Symbol",
    )
    fig.colorbar(im, cax=fig.add_axes([0.53, 0.34, 0.39, 0.013]), orientation="horizontal")
    visible, detected, clutter = a[:, :, :3].sum(axis=(0, 1))
    text(fig, 0.06, 0.244, "What the simulator generated", 13, INK, True)
    text(
        fig,
        0.06,
        0.20,
        f"Of {int(visible):,} visible paths, {int(detected):,} were detected ({detected / visible:.4f}, target 0.9). Poisson clutter added {int(clutter):,} rows ({clutter / a[:, :, 0].size:.5f} per scan, target 1).",
        10.7,
    )
    text(
        fig,
        0.06,
        0.164,
        f"The mean squared whitened error per channel coordinate was {a[:, :, 4].sum() / (5 * visible):.4f}, with a target of 1. The panels show the first ten",
        10.7,
    )
    text(
        fig,
        0.06,
        0.129,
        "simulated vehicle paths and the first received pilot frame. The simulator linearizes at the true channel to produce noisy local estimates.",
        10.7,
    )
    text(
        fig,
        0.06,
        0.094,
        "The filters receive unordered measurements and covariance blocks. They have no path identities, true vehicle states or true landmark positions.",
        10.1,
        GRAY,
    )
    return fig


def accuracy(new, old):
    bars, curves = reference()
    f = page(
        2,
        "Accuracy",
        "Position accuracy with the new environment",
        "All estimators retain the same settings, motion, detections and clutter draws. The complex gains and the channel-error generation changed.",
    )
    for j, (m, title) in enumerate(
        ((RBP, "RBP-PMBM, 2,000 particles"), (EK[2], "EK-PMBM, γ = 10"))
    ):
        a = axes(f, [0.09 + j * 0.46, 0.507, 0.388, 0.202], title + "   /   position MAE (m)")
        for values, color, linestyle, name in [
            (new[m][:, :, 5].mean(0), BLUE, "-", "New environment"),
            (old[m][:, :, 5].mean(0), GREEN, ":", "Previous generator"),
            (curves[m][:, 2], RUST, "--", "Paper"),
        ]:
            a.plot(T, values, color=color, ls=linestyle, lw=2, label=name)
        a.set_xlim(1, 40)
        a.set_xticks([1, 10, 20, 30, 40])
        a.set_xlabel("Update", color=GRAY, fontsize=9)
    f.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.778),
        ncol=3,
        frameon=False,
    )
    text(f, 0.06, 0.42, "Position RMSE over 40 updates", 13, INK, True)
    rows = []
    for m in TABLE_II:
        x = per_trial(new[m])[:, 0]
        prev = per_trial(old[m])[:, 0]
        rows.append(
            (
                LABELS[m],
                COLOR[m],
                f"{len(x):,}",
                f"{bars[m][0]:.3f}",
                f"{prev.mean():.3f}",
                f"{x.mean():.3f}",
                f"{np.median(x):.3f}",
                str(sum(x > 1)),
            )
        )
    table(
        f,
        0.37,
        [0.065, 0.31, 0.412, 0.544, 0.664, 0.815, 0.934],
        ["Filter", "Trials", "Paper (m)", "Previous (m)", "New (m)", "Median (m)", "Over 1 m"],
        rows,
        0.043,
    )
    text(
        f,
        0.06,
        0.148,
        "The mean is the average of the trajectory RMSEs. Median and count above 1 m refer to those same new trials. All trials were retained.",
        10.3,
        GRAY,
    )
    text(
        f,
        0.06,
        0.112,
        "Published values are estimates from Figures 7–8. The particle results use the first ten input sequences. Each EK method uses all 1,000.",
        10.3,
        GRAY,
    )
    return f


def mapping(new):
    bars, curves = reference()
    f = page(
        3,
        "Mapping",
        "Virtual anchors and scattering points",
        "GOSPA scores compare the reported map to all four landmarks of each type. Both axes for error are logarithmic. Lower is better.",
    )
    for i, (col, title) in enumerate(((8, "Virtual anchors"), (9, "Scattering points"))):
        a = axes(f, [0.09 + i * 0.46, 0.502, 0.394, 0.208], title + "   /   GOSPA (m)")
        for m, style in [(RBP, "-"), (EK[2], "-")]:
            a.plot(
                T, new[m][:, :, col].mean(0), color=COLOR[m], ls=style, lw=2, label=LABELS[m]
            )
            a.plot(
                T,
                curves[m][:, i],
                color=COLOR[m],
                ls="--",
                lw=1.5,
                label="Paper " + LABELS[m].split()[0],
            )
        a.set_yscale("log")
        a.set_xlim(1, 40)
        a.set_xticks([1, 10, 20, 30, 40])
        a.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]))
        a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        a.yaxis.set_minor_locator(NullLocator())
        a.set_xlabel("Update", color=GRAY, fontsize=9)
    f.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.778),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    text(f, 0.06, 0.415, "Each pair shows published / new error", 13, INK, True)
    rows = []
    for m in TABLE_II:
        data = new[m]
        target = np.r_[bars[m][1:], curves[m][-1, :2]]
        values = np.r_[per_trial(data)[:, 1:].mean(0), data[:, -1, 8:10].mean(0)]
        rows.append(
            (
                LABELS[m],
                COLOR[m],
                *[f"{x:.3f} / {y:.3f}" for x, y in zip(target, values, strict=True)],
                f"{(data[:, -1, 10:12] == 4).all(1).sum()} / {len(data):,}",
            )
        )
    table(
        f,
        0.37,
        [0.065, 0.38, 0.508, 0.65, 0.79, 0.934],
        ["Method", "Yaw (°)", "Bias (m)", "VA at 40 (m)", "SP at 40 (m)", "Both counts = 4"],
        rows,
        0.043,
    )
    text(
        f,
        0.06,
        0.145,
        "Yaw and clock bias use RMSE. The final column counts trials reporting exactly four virtual anchors and four scatterers at update 40.",
        10.3,
        GRAY,
    )
    text(
        f,
        0.06,
        0.11,
        "With a cutoff of 20 m, each extra or missed object adds 200 m² before the square root. A single counting error can dominate GOSPA.",
        10.3,
        GRAY,
    )
    return f


def timing(new, clocks):
    f = page(
        4,
        "Speed and limits",
        "Runtime and association complexity",
        "Serial replay on one Intel Core i9-12900HX CPU core. The first 40-scan trajectory ran once per particle variant and three times per EK variant.",
        13,
    )
    rows = []
    for m in (GNN, CAP10, RBP, EK[1], EK[0], EK[2]):
        a = new[m]
        vals = per_trial(a)[:, 0]
        rows.append(
            (
                LABELS[m],
                COLOR[m],
                f"{vals.mean():.4f}",
                f"{a[:, :, 12].mean():.2f}",
                f"{np.median(a[:, :, 13]):.2f}" if m not in EK else "—",
                f"{clocks[m]:,.2f}",
                f"{TABLE_II[m]:,.1f}" if m in TABLE_II else "—",
            )
        )
    table(
        f,
        0.757,
        [0.065, 0.393, 0.539, 0.676, 0.801, 0.934],
        [
            "Filter",
            "Position RMSE (m)",
            "Mean hypotheses",
            "Median ESS",
            "Python (ms)",
            "Paper (ms)",
        ],
        rows,
        0.04,
    )
    text(
        f,
        0.06,
        0.47,
        "The numbers in parentheses are per-particle history caps. GNN-PMB keeps one history. ESS is the effective particle count out of 2,000.",
        10.2,
        GRAY,
    )
    text(
        f,
        0.06,
        0.438,
        "Local time includes map readout. Table II used MATLAB on a different processor and reported prediction plus update.",
        10.2,
        GRAY,
    )
    text(f, 0.06, 0.373, "What changed", 13, INK, True)
    text(
        f,
        0.06,
        0.332,
        "Reflections come from four wall planes. Propagation distance sets each complex path phase. All paths share the same noisy pilot grid.",
        10.5,
    )
    text(
        f,
        0.06,
        0.298,
        "The simulator projects that noise through the joint model. The previous generator drew independent errors after inverting its Fisher matrix.",
        10.5,
    )
    text(f, 0.06, 0.237, "Limits on the comparison", 13, INK, True)
    text(
        f,
        0.06,
        0.195,
        "The pilot weights and receiver combiner were unavailable. We kept fixed random-phase transmit beams and full digital reception.",
        10.5,
    )
    text(
        f,
        0.06,
        0.161,
        "This is a local Gaussian error model, with the correct delay neighborhood assumed. It does not discover paths from scratch. The filters",
        10.5,
    )
    text(
        f,
        0.06,
        0.127,
        "use the public RFS engines with per-path covariance blocks. The particle method retains Gaussian spatial priors and linearized updates.",
        10.5,
    )
    text(
        f,
        0.06,
        0.093,
        "Map merging affects readout only. The EK methods use the independent radio adapter. These implementation differences remain.",
        10.5,
    )
    return f


def graph_comparison(new):
    """Separate the effect of future observations from reoptimizing the final graph."""
    with np.load(DATA / "isam2.npz") as archive:
        smooth = archive["smoothed"]
        stats = archive["stats"]
        seeds = archive["seeds"]
        fields = archive["stats_columns"].tolist()
    online, batch = new["isam2"], new["isam2-ba"]
    n = len(online)
    series = [online, smooth, batch]
    labels = ["iSAM2 online", "Final iSAM2 trajectory", "iSAM2 + BA (offline)"]
    colors = [BLUE, RUST, GREEN]
    errors = np.stack([per_trial(a)[:, 0] for a in series], axis=1)
    save_csv(
        DATA / "isam2_trials.csv",
        ["seed", "online_rmse_m", "final_isam2_rmse_m", "ba_rmse_m", *fields],
        [[seed, *err, *row] for seed, err, row in zip(seeds, errors, stats, strict=True)],
    )
    save_csv(
        DATA / "isam2_frames.csv",
        ["step", "online_position_mae_m", "final_isam2_position_mae_m", "ba_position_mae_m"],
        [[k, *[a[:, k - 1, 5].mean() for a in series]] for k in T],
    )
    with np.load(DATA / "isam2_prior_control.npz") as control:
        assert control["particle_prior"].item()
        np.testing.assert_array_equal(control["seeds"], seeds[:10])
        first = per_trial(online[:10])[:, 0].mean()
        alt = per_trial(control["online"])[:, 0].mean()
    with (DATA / "isam2_timing.csv").open() as f:
        times = np.loadtxt(f, delimiter=",", skiprows=1).mean(0)
    f = page(
        5,
        "Additional comparison",
        "iSAM2 online and after bundle adjustment",
        "The same 1,000 trajectories and 40,000 scans. These are additional GTSAM runs. Ge et al. did not benchmark these methods.",
    )
    ax = axes(f, [0.09, 0.515, 0.385, 0.193], "Mean absolute position error by scan (m)")
    bx = axes(f, [0.553, 0.515, 0.382, 0.193], "Effect of the final solve on position RMSE")
    for a, label, color, style in zip(series, labels, colors, ["-", "-", ":"], strict=True):
        ax.plot(T, a[:, :, 5].mean(0), color=color, label=label, lw=2.2, ls=style)
    ax.set_xlim(1, 40)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_xlabel("Update", color=GRAY, fontsize=9)
    ax.set_ylim(bottom=0)
    # Symmetric log scale resolves changes near zero without hiding the tail.
    diff = 1000 * (errors[:, 2] - errors[:, 1])
    bx.scatter(errors[:, 1], diff, color=GREEN, s=10, alpha=0.43, edgecolors="none")
    bx.set_yscale("symlog", linthresh=0.01)
    bx.axhline(0, color=GRAY, lw=0.8)
    bx.set_xlabel("Final iSAM2 RMSE (m)", color=GRAY, fontsize=9)
    bx.set_ylabel("BA minus final iSAM2 (mm)", color=GRAY, fontsize=9)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.785),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    rows = []
    for j, (a, label, color) in enumerate(zip(series, labels, colors, strict=True)):
        vals = per_trial(a).mean(0)
        mapping = [f"{v:.3f}" for v in a[:, -1, 8:10].mean(0)] if j != 1 else ["—", "—"]
        rows.append(
            (label, color, f"{vals[0]:.6f}", f"{vals[1]:.4f}", f"{vals[2]:.4f}", *mapping)
        )
    table(
        f,
        0.420,
        [0.065, 0.418, 0.548, 0.68, 0.808, 0.935],
        ["Estimate", "Position (m)", "Yaw (°)", "Bias (m)", "VA at 40 (m)", "SP at 40 (m)"],
        rows,
        0.041,
    )
    text(
        f,
        0.06,
        0.252,
        "The first three scores are mean trajectory RMSEs. Only the online row uses no future observations. BA refines the same poses and",
        10.35,
    )
    text(
        f,
        0.06,
        0.218,
        "landmarks with fixed associations. The middle row isolates the trajectory already available at the last iSAM2 update.",
        10.35,
    )
    text(
        f,
        0.06,
        0.173,
        f"One-core replay took {times[2]:.2f} ms per online scan and {times[4]:.1f} ms extra per 40-scan batch. The solver reached its 50-iteration limit in {int(sum(stats[:, 2] >= 50))} of {n:,} laps.",
        10.35,
    )
    text(
        f,
        0.06,
        0.132,
        f"iSAM2 allows new candidates after the first scan. For the first ten laps, online RMSE was {first:.3f} m. Using the particle configuration’s",
        10.35,
        GRAY,
    )
    text(
        f,
        0.06,
        0.098,
        f"small initial weights and zero later birth mass gave {alt:.3f} m, disallowing new candidate tracks after scan one.",
        10.35,
        GRAY,
    )
    return f


def main():
    new = collect(WORKLOAD, DATA)["waveform"]
    old = read_results({"joint": WORKLOADS["joint"]})["joint"]
    pairs = []
    for method in ORDER:
        pairs.append([method, len(new[method]), *paired(new[method], old[method])])
    save_csv(
        DATA / "environment_change.csv",
        [
            "method",
            "trials",
            "mean_new_minus_old_m",
            "ci95_low_m",
            "ci95_high_m",
            "median_absolute_delta_m",
            "pairs_over_1cm",
        ],
        pairs,
    )
    clocks = serial(DATA)
    pages = [
        environment(),
        accuracy(new, old),
        mapping(new),
        timing(new, clocks),
        graph_comparison(new),
    ]
    with PdfPages(
        DATA / "report.pdf", metadata={"Title": "Radio SLAM | OFDM environment rerun"}
    ) as pdf:
        for i, fig in enumerate(pages, 1):
            fig.texts[1].set_text(f"{i:02}    /    {len(pages):02}")
            fig.canvas.draw()
            for item in fig.texts:
                box = item.get_window_extent().transformed(fig.transFigure.inverted())
                if box.x1 > 0.955 or box.x0 < 0.04:
                    print(f"Page {i}: check right edge {box.x1:.3f} {item.get_text()}")
            if i == 5:
                fig.savefig(DATA / "isam2.png", dpi=145)
            if i <= 2:
                fig.savefig(DATA / ("environment.png" if i == 1 else "accuracy.png"), dpi=145)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
