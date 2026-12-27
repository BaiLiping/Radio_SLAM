"""Compare installed radio SLAM methods at matching frame IDs and timestamps."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from ..io import write_csv
from ..model import available_filters
from ..slam import RadioSLAM
from .simulation import demo_config, score, simulate

FILTERS = available_filters()
# Bundle adjustment revisits an existing graph. It has no separate online solver.
BA = "isam2-ba"
CASES = FILTERS + ((BA,) if "isam2" in FILTERS else ())
NAMES = {
    "pmbm": "PMBM",
    "gnn-pmb": "GNN-PMB",
    "pmb": "PMB",
    "bp-ekf": "BP-EKF",
    "bp-pf": "BP-PF",
    "isam2": "iSAM2",
    BA: "iSAM2 + BA (offline)",
}
ERRORS = {
    "position_error_m": "position_rmse_m",
    "height_error_m": "height_rmse_m",
    "height_std_m": "height_rms_std_m",
    "heading_error_deg": "heading_rmse_deg",
    "clock_error_m": "clock_rmse_m",
    "va_gospa_m": "va_rms_gospa_m",
    "sp_gospa_m": "sp_rms_gospa_m",
}


def run_lap(seeds, *, frames=40, config=None):
    """Reuse the unlabelled observations and particle seed for every method."""
    seed, filter_seed = seeds
    config = demo_config() if config is None else config
    scans, truth = simulate(config, seed=seed, frames=frames)
    rows = []
    for name in FILTERS:
        slam = RadioSLAM(replace(config, filter_name=name), seed=filter_seed)
        estimates = [slam.step(scan) for scan in scans]
        rows.extend(_frame_rows(name, estimates, truth, seed, filter_seed))
        if name == "isam2":
            # Score the online snapshots first, then adjust this same completed graph.
            rows.extend(_frame_rows(BA, slam.bundle_adjust(), truth, seed, filter_seed))
    return sorted(rows, key=lambda row: row["frame_id"])


def _frame_rows(name, estimates, truth, seed, filter_seed):
    metrics = score(estimates, truth)
    for e, errors in zip(estimates, metrics, strict=True):
        yield dict(
            seed=seed,
            filter_seed=filter_seed,
            frame_id=e.frame_id,
            time_s=e.time_s,
            case=name,
            x_m=e.mean[0],
            y_m=e.mean[1],
            z_m=e.mean[2],
            heading_rad=e.mean[3],
            clock_bias_m=e.mean[4],
            position_error_m=errors["position_m"],
            height_error_m=errors["height_m"],
            height_std_m=np.sqrt(e.covariance[2, 2]),
            heading_error_deg=errors["heading_deg"],
            clock_error_m=errors["clock_m"],
            va_gospa_m=errors["va_gospa_m"],
            sp_gospa_m=errors["sp_gospa_m"],
            va=sum(t.best.kind == "VA" for t in e.landmarks),
            sp=sum(t.best.kind == "SP" for t in e.landmarks),
            ess=e.effective_particles,
            converged=bool(e.converged),
        )


def summarize(rows):
    """Compute each frame's RMS errors across a complete set of paired trials."""
    index = {}
    times = {}
    trials = set()
    for row in rows:
        frame, time = row["frame_id"], row["time_s"]
        seed = (row["seed"], row["filter_seed"])
        if times.setdefault(frame, time) != time:
            raise ValueError(f"Inconsistent time for frame {frame}")
        if row["case"] not in CASES:
            raise ValueError(f"Unknown filter {row['case']}")
        group = index.setdefault((frame, row["case"]), {})
        if seed in group:
            raise ValueError(f"Duplicate result for {seed}, frame {frame}, {row['case']}")
        group[seed] = row
        trials.add(seed)
    if not trials:
        raise ValueError("No frame results")
    summary = []
    for frame, time in sorted(times.items()):
        for name in CASES:
            group = index.get((frame, name), {})
            if group.keys() != trials:
                raise ValueError(f"Missing trials for frame {frame}, {name}")
            samples = list(group.values())
            summary.append(
                dict(
                    frame_id=frame,
                    time_s=time,
                    case=name,
                    trials=len(samples),
                    **{
                        dest: float(np.sqrt(np.mean(np.square([r[src] for r in samples]))))
                        for src, dest in ERRORS.items()
                    },
                    mean_va=float(np.mean([r["va"] for r in samples])),
                    mean_sp=float(np.mean([r["sp"] for r in samples])),
                    both_counts_correct=sum(r["va"] == r["sp"] == 4 for r in samples),
                    mean_ess=float(np.mean([r["ess"] for r in samples]))
                    if samples[0]["ess"] is not None
                    else None,
                    unconverged=sum(not r["converged"] for r in samples),
                )
            )
    return summary


# The first three methods often overlap. Stagger symbols along each curve.
STYLES = {
    "pmbm": ("#173e64", "-", "o"),
    "gnn-pmb": ("#1789be", (0, (5, 2)), "s"),
    "pmb": ("#00816c", (0, (1.3, 1.5)), "^"),
    "bp-ekf": ("#c34b16", "-", "D"),
    "bp-pf": ("#8253af", (0, (5, 2, 1, 2)), "v"),
    "isam2": ("#bb2256", "-", "P"),
    BA: ("#735100", (0, (6, 2)), "X"),
}
PANELS = {
    "position_rmse_m": "3D position RMSE (m)",
    "height_rmse_m": "Height RMSE (m)",
    "heading_rmse_deg": "Heading RMSE (°)",
    "clock_rmse_m": "Clock bias RMSE (m)",
    "va_rms_gospa_m": "Virtual anchors · RMS GOSPA (m)",
    "sp_rms_gospa_m": "Scatterers · RMS GOSPA (m)",
    "height_rms_std_m": "Reported height uncertainty · RMS σ (m)",
    "both_counts_correct": "Laps with both landmark counts correct",
}


def plot_comparison(path, summary):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    grouped = {name: [r for r in summary if r["case"] == name] for name in CASES}
    frames = [r["frame_id"] for r in grouped[FILTERS[0]]]
    count = summary[0]["trials"]
    ink, muted = "#162e44", "#455d73"
    fig = Figure(figsize=(13, 13.4), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 2)
    fig.subplots_adjust(
        left=0.077, right=0.965, top=0.83, bottom=0.064, hspace=0.59, wspace=0.18
    )
    fig.text(0.055, 0.95, "Radio SLAM by frame", fontweight="bold", color=ink, fontsize=23)
    subtitle = (
        f"{count} paired synthetic laps   /   {len(frames)} scans per lap   /   "
        f"{len(FILTERS)} online filters on the same scans"
    )
    if BA in CASES:
        subtitle += "   /   offline bundle adjustment after each lap"
    fig.text(
        0.055,
        0.921,
        subtitle,
        color=muted,
        fontsize=12,
    )
    for ax, (key, title) in zip(axes.flat, PANELS.items(), strict=True):
        ax.set_title(title, loc="left", color=ink, fontsize=13, pad=11, fontweight="bold")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce6ec", linewidth=0.9)
        ax.grid(axis="x", color="#edf1f4", linewidth=0.7)
        ax.tick_params(colors=muted, labelsize=10, length=0, pad=6)
        for i, name in enumerate(CASES):
            color, ls, marker = STYLES[name]
            ax.plot(
                frames,
                [r[key] for r in grouped[name]],
                color=color,
                label=NAMES[name],
                ls=ls,
                lw=2.3 if i == 0 else 1.7,
                marker=marker,
                ms=5,
                markevery=(i, len(CASES)),
                mec="white",
                mew=0.55,
            )
        ticks = [frames[0], *(f for f in frames[1:-1] if f % 5 == 0), frames[-1]]
        ax.set_xticks(ticks)
        ax.set_xlim(frames[0] - 0.45, frames[-1] + 0.45)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=key == "both_counts_correct"))
        ax.set_ylim(bottom=0)
        if key == "both_counts_correct":
            ax.set_ylim(0, count * 1.04)
            ax.set_yticks(np.unique(np.linspace(0, count, 4).round().astype(int)))
    for ax in axes[-1]:
        ax.set_xlabel("Source frame", fontsize=11, color=muted, labelpad=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=len(CASES),
        loc="center left",
        bbox_to_anchor=(0.046, 0.886),
        frameon=False,
        handlelength=2.4,
        columnspacing=1.2,
        fontsize=12,
        labelcolor=ink,
    )
    fig.savefig(path)


def comparison_table(rows, field, *, counts=False):
    """Rank online estimates only, preserving ties at the displayed precision."""
    lines = [
        "| Frame | Time (s) | " + " | ".join(NAMES[k] for k in CASES) + " |",
        "|" + " ---: |" * (2 + len(CASES)),
    ]
    by_frame = {}
    for row in rows:
        by_frame.setdefault((row["frame_id"], row["time_s"]), {})[row["case"]] = row[field]
    for (frame, time), results in sorted(by_frame.items()):
        values = [round(results[k], 3) for k in FILTERS]
        best = (max if counts else min)(values)
        cells = []
        for value in values:
            cell = str(value) if counts else f"{value:.3f}"
            cells.append(
                f"**{cell}**" if value == best and min(values) != max(values) else cell
            )
        if BA in CASES:
            cells.append(str(results[BA]) if counts else f"{results[BA]:.3f}")
        lines.append(f"| {frame} | {time:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(output, summary, demo, first_seed, trials):
    text = [
        "# Radio SLAM by source frame",
        f"All {len(FILTERS)} online filters receive the same unlabelled scans in each lap and estimate "
        "receiver height. The tables summarize "
        f"{trials} paired synthetic laps with simulation seeds {first_seed}–{first_seed + trials - 1} "
        "and particle seeds 1,000 higher. The [default demo](#default-demo) is shown separately.",
    ]
    if BA in CASES:
        text.append(
            "**iSAM2 + BA (offline)** uses bundle adjustment after the last scan of each lap. "
            "It refines the receiver trajectory and landmark coordinates together using the "
            "same iSAM2 graph. The labels, types, associations and landmarks eligible for "
            "reporting at each frame stay fixed. Later observations can improve earlier "
            "positions and uncertainty estimates. The online iSAM2 column preserves each "
            "estimate as it was returned at that frame."
        )
    text.extend(
        [
            "[Frame statistics (CSV)](frame-results.csv) · [All trial estimates (CSV)](trial-frames.csv) · "
            "[Default demo estimates (CSV)](demo-frames.csv)",
            "![Receiver and map performance by source frame](frame-results.png)",
            "The receiver errors and 3D GOSPA values are root mean squares over trials at each "
            "frame. Bold values mark the lowest online error or highest online count at the displayed precision. "
            "Rows where all online filters tie have no highlight. The figure also shows the square root of "
            "the mean reported height variance. Compare this uncertainty with the measured height RMSE.",
            "## Position RMSE (m)",
            comparison_table(summary, "position_rmse_m"),
            "## Height, heading, clock and map results",
            "Expand a metric to see the values for every frame. GOSPA scores use a 20 m cutoff, order 2 "
            "and α = 2. The count table reports how many laps have exactly four virtual anchors and "
            "four scatterers at the given frame.",
        ]
    )
    for key in (
        "height_rmse_m",
        "heading_rmse_deg",
        "clock_rmse_m",
        "va_rms_gospa_m",
        "sp_rms_gospa_m",
        "both_counts_correct",
    ):
        text.extend(
            [
                f"<details><summary>{PANELS[key]}</summary>",
                comparison_table(summary, key, counts=key == "both_counts_correct"),
                "</details>",
            ]
        )
    text.extend(
        [
            "## Default demo",
            "This lap uses simulation seed 7 and particle seed 123. The table shows the 3D distance "
            "between each estimated receiver position and the reference position at that frame. "
            "The [demo CSV](demo-frames.csv) includes each estimated pose, clock bias, receiver errors, "
            "map errors and landmark counts.",
            "<details><summary>Position error (m)</summary>",
            comparison_table(demo, "position_error_m"),
            "</details>",
        ]
    )
    (output / "frame-results.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def compare(output, *, trials, first_seed, jobs):
    """Run the default demo separately from the paired Monte Carlo trials."""
    if jobs < 1 or trials < 1 or first_seed < 0:
        raise ValueError("Use positive jobs and trials and a nonnegative first seed")
    if find_spec("matplotlib") is None:
        raise ValueError('Install plotting support with pip install -e ".[plot]"')
    if "isam2" not in FILTERS:
        print('Running without GTSAM. Include iSAM2 with pip install -e ".[isam2]"')
    output.mkdir(exist_ok=True, parents=True)
    seeds = [(s, s + 1000) for s in range(first_seed, first_seed + trials)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        laps = pool.map(run_lap, [(7, 123), *seeds])
        demo = next(laps)
        write_csv(output / "demo-frames.csv", demo)
        print("Saved the default demo", flush=True)
        for i, lap in enumerate(laps, 1):
            rows.extend(lap)
            print(f"Completed {i}/{trials} paired laps", flush=True)
    summary = summarize(rows)
    write_csv(output / "trial-frames.csv", rows)
    write_csv(output / "frame-results.csv", summary)
    plot_comparison(output / "frame-results.png", summary)
    write_report(output, summary, demo, first_seed, trials)
    print(f"Saved {len(rows):,} trial estimates and {len(demo)} demo estimates in {output}")
