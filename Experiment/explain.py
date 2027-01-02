"""Reproduce the two failure analyses on the archived OFDM trajectories."""

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .environment import DATA
from .report import BLUE, GRAY, GREEN, RUST, axes, page, plt, table, text
from .run import EK, PARTICLE, RBP
from .summarize import paired, per_trial, save_csv

VARIANTS = {
    "baseline": "As run",
    "4R": "Double reported noise std.",
    "guided": "Eight guided candidates",
}
COLORS = (BLUE, RUST, GREEN)


def diagnostics_page(i, title, subtitle):
    fig = page(i, "Failure analysis", title, subtitle)
    fig.texts[1].set_text(f"0{i}    /    02")
    return fig


def load_particles():
    results = {}
    for key in VARIANTS:
        values = np.genfromtxt(DATA / f"particle_{key}.csv", delimiter=",", names=True).reshape(
            10, 40
        )
        assert np.array_equal(values["step"], np.tile(np.arange(1, 41), (10, 1)))
        assert np.array_equal(values["trial"], np.repeat(np.arange(1, 11)[:, None], 40, axis=1))
        results[key] = values
    with np.load(DATA / "waveform_rbp.npz") as f:
        baseline = f[RBP]
    for key, col in (
        ("position_error_m", 5),
        ("va_gospa_m", 8),
        ("sp_gospa_m", 9),
        ("ess", 13),
    ):
        np.testing.assert_allclose(results["baseline"][key], baseline[:, :, col], atol=1e-8)
    return results


def particles():
    trials = load_particles()
    base = trials["baseline"]
    known = base[base["direct_detected"] == 1]
    sigma = np.median(known["direct_range_std_m"])
    predicted = np.median(known["predicted_range_std_m"])
    ess = np.median(base["ess"])
    n = len(known)
    fig = diagnostics_page(
        1,
        "Why do so few receiver particles matter?",
        "Ten trajectories, 400 scans, 2,000 particles. We replayed the same observations and changed one filter setting at a time.",
    )
    ax = axes(fig, [0.092, 0.514, 0.38, 0.212], "Effective sample size before resampling")
    bx = axes(fig, [0.556, 0.514, 0.38, 0.212], "Position RMSE for each trial (m)")
    rows = []
    summary = []
    for j, (key, label) in enumerate(VARIANTS.items()):
        x = trials[key]
        color = COLORS[j]
        sorted_ess = np.sort(x["ess"].ravel())
        rmse = np.sqrt(np.mean(x["position_error_m"] ** 2, axis=1))
        ax.step(sorted_ess, np.arange(1, 401) / 4, where="post", color=color, lw=2, label=label)
        bx.scatter(
            np.arange(1, 11) + 0.16 * (j - 1),
            rmse,
            color=color,
            s=22,
            marker=["o", "s", "D"][j],
        )
        values = [
            np.median(x["ess"]),
            np.median(x["largest_weight"]) * 100,
            np.median(x["distinct_parents"]),
            rmse.mean(),
            x["va_gospa_m"][:, -1].mean(),
            x["sp_gospa_m"][:, -1].mean(),
        ]
        rows.append(
            (
                label,
                color,
                *[f"{a:.2f}" if k != 3 else f"{a:.3f}" for k, a in enumerate(values)],
            )
        )
        summary.append([key, *values, int(np.sum(x["ess"] < 2))])
    save_csv(
        DATA / "particle_summary.csv",
        [
            "mode",
            "median_ess",
            "median_peak_weight_pct",
            "median_parents",
            "position_rmse_m",
            "final_va_gospa_m",
            "final_sp_gospa_m",
            "steps_below_2_ess",
        ],
        summary,
    )
    ax.set_xscale("log")
    ax.set_xlim(1, 2000)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Effective particles, cumulative share of scans", fontsize=9, color=GRAY)
    bx.set_xticks(np.arange(1, 11))
    bx.set_ylim(bottom=0)
    bx.set_xlabel("Trial", fontsize=9, color=GRAY)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.786),
        ncol=3,
        frameon=False,
    )
    table(
        fig,
        0.411,
        [0.067, 0.39, 0.538, 0.64, 0.749, 0.839, 0.935],
        ["Replay", "Median ESS", "Peak share (%)", "Parents", "RMSE (m)", "VA (m)", "SP (m)"],
        rows,
        0.04,
    )
    text(
        fig,
        0.06,
        0.249,
        "Peak share and distinct resampling parents are medians. VA and SP are final GOSPA. Both alternatives are diagnostic changes.",
        10.2,
        GRAY,
    )
    text(
        fig,
        0.06,
        0.201,
        f"The direct path was detected in {n} scans. Its median range noise was {sigma * 100:.2f} cm. Predicted ranges across the particle cloud had",
        10.6,
    )
    text(
        fig,
        0.06,
        0.168,
        f"a median spread of {predicted * 100:.1f} cm. Only {np.median(known['direct_gate_count']):.0f} particles typically passed the five-coordinate direct-path gate.",
        10.6,
    )
    text(
        fig,
        0.06,
        0.134,
        f"Using the true direct-path row alone after the replay gave median hypothetical ESS {np.median(known['direct_only_ess']):.2f}. The actual filter, using all paths",
        10.6,
    )
    text(
        fig,
        0.06,
        0.101,
        f"without identities, had median ESS {ess:.2f}. The diagnostic labels were never passed to the estimators.",
        10.6,
    )
    return fig


def spike_counts(x, local, detail):
    # Recover direct and SP detection only AFTER the estimates have been saved.
    with np.load(DATA / "diagnostics.npz") as f:
        audit = f["audit"]
    rows = []
    for i, seq in enumerate(audit):
        rng = np.random.default_rng(np.random.SeedSequence(529032 + i).spawn(6)[1])
        for frame in seq[:3]:
            hit = rng.random(int(frame[0])) < 0.9
            assert hit.sum() == frame[1]
            rng.normal(size=(hit.sum(), 5))
        rows.append(
            (
                529032 + i,
                int(hit[0]),
                int(hit[5:].any()),
                int((detail[i, 2, :, 1] > 0).any()),
                x[i, 2, 5],
                local[i, 2],
            )
        )
    save_csv(
        DATA / "third_scan.csv",
        [
            "seed",
            "direct_detected",
            "scatterer_detected",
            "mixed_type_hypothesis",
            "baseline_error_m",
            "local_one_block_error_m",
        ],
        rows,
    )
    severe = per_trial(x)[:, 0] > 5
    print(
        "RMSE over 5m",
        severe.sum(),
        "third scan >5m",
        (x[severe, 2, 5] > 5).sum(),
        "third-scan mixed, direct, SP",
        np.sum(np.array(rows)[severe][:, [3, 1, 2]], axis=0),
        "third-scan counterfactual >5m",
        (local[severe, 2] > 5).sum(),
    )


def map_decomposition():
    # c^2/alpha = 200 m² per count mismatch is a rigorous lower bound.
    rows = []
    for file in ("rbp", "gnn", "cap10", "ek"):
        with np.load(DATA / f"waveform_{file}.npz") as f:
            for m in EK if file == "ek" else (PARTICLE[file],):
                x = f[m][:, -1]
                for i, kind in enumerate(("VA", "SP")):
                    diff = abs(x[:, 10 + i] - 4)
                    bound = 200 * diff.sum() / np.sum(x[:, 8 + i] ** 2)
                    assert 0 <= bound <= 1 + 1e-10
                    rows.append((m, kind, len(x), int((diff > 0).sum()), bound))
    save_csv(
        DATA / "map_count_penalty.csv",
        [
            "method",
            "type",
            "trials",
            "final_count_mismatches",
            "minimum_fraction_squared_gospa_from_counts",
        ],
        rows,
    )


def extended():
    with np.load(DATA / "waveform_ek.npz") as f:
        x = f[EK[2]]
    with np.load(DATA / "ek_diagnostic.npz") as f:
        y = f["one_block"]
        local = f["local_one_block_error_m"]
        detail = f["hypotheses"]
    assert len(x) == len(y) == 1000 and np.isfinite(y).all()
    fig = diagnostics_page(
        2,
        "Why can a single EK update move the vehicle so far?",
        "In the reconstructed EK-PMBM, one ambiguous observation can enter a joint update as both a reflection and a scatterer.",
    )
    a = axes(fig, [0.09, 0.513, 0.38, 0.211], "Trial 438   /   position error (m)")
    b = axes(fig, [0.556, 0.513, 0.38, 0.211], "Trial RMSE with one block per path (m)")
    times = np.arange(1, 41)
    rows = []
    for name, color, results in (
        ("Original joint update", BLUE, x),
        ("One block per path", GREEN, y),
    ):
        a.plot(times, results[437, :, 5], color=color, lw=2, label=name)
        v = per_trial(results)[:, 0]
        rows.append(
            (
                name,
                color,
                f"{v.mean():.3f}",
                f"{np.median(v):.3f}",
                str(sum(v > 1)),
                f"{v.max():.2f}",
                *[f"{u:.2f}" for u in results[:, -1, 8:10].mean(0)],
            )
        )
    a.set_xlim(1, 40)
    a.set_xticks([1, 10, 20, 30, 40])
    a.set_xlabel("Update", fontsize=9, color=GRAY)
    a.set_yscale("log")
    b.scatter(
        per_trial(x)[:, 0], per_trial(y)[:, 0], s=7, color=BLUE, alpha=0.43, edgecolors="none"
    )
    b.set(xscale="log", yscale="log", xlim=(0.05, 150), ylim=(0.05, 150))
    b.plot([0.05, 150], [0.05, 150], c=GRAY, ls="--", lw=1)
    b.set_xlabel(
        "Original trial RMSE (m)    •    Below the line favors one block",
        fontsize=9,
        color=GRAY,
    )
    for axis in (a.yaxis, b.xaxis, b.yaxis):
        axis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda u, _: f"{u:g}"))
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.05, 0.786),
        ncol=2,
        frameon=False,
    )
    table(
        fig,
        0.412,
        [0.066, 0.389, 0.508, 0.644, 0.749, 0.84, 0.933],
        [
            "1,000 trials",
            "Mean (m)",
            "Median (m)",
            "Trials > 1 m",
            "Max (m)",
            "VA (m)",
            "SP (m)",
        ],
        rows,
        0.043,
    )
    text(
        fig,
        0.06,
        0.284,
        "Position columns use per-trial RMSE. VA and SP show final GOSPA. All trials use the same inputs and initial priors.",
        10.2,
        GRAY,
    )
    text(
        fig,
        0.06,
        0.234,
        "Using the same noise twice makes its contribution cancel when the two residuals are subtracted. A mismatch between the type",
        10.6,
    )
    text(
        fig,
        0.06,
        0.201,
        "predictions can then force an unrealistically large correction. At step 3 of trial 438, changing only this update with the original",
        10.6,
    )
    text(
        fig,
        0.06,
        0.168,
        f"prior and assignments lowered the error from {x[437, 2, 5]:.2f} m to {local[437, 2]:.2f} m. The replay uses the most probable type once, keeping the other",
        10.6,
    )
    text(
        fig,
        0.06,
        0.135,
        "type and its probability for the next update. This diagnostic is specific to our implementation. It changes the published update rule.",
        10.6,
    )
    spike_counts(x, local, detail)
    map_decomposition()
    n_mixed = (detail[:, :, :, 1] > 0).any(axis=-1)
    spikes = (x[:, :, 5] > 5) & (np.c_[np.zeros(len(x)), x[:, :-1, 5]] < 1)
    print(
        "New >5m jumps from under 1m",
        spikes.sum(),
        "with mixed types",
        (spikes & n_mixed).sum(),
    )
    print("Paired change in RMSE", paired(y, x)[:3])
    return fig


if __name__ == "__main__":
    with PdfPages(
        DATA / "diagnosis.pdf", metadata={"Title": "Radio SLAM | Failure analysis"}
    ) as pdf:
        for i, fig in enumerate([particles(), extended()], 1):
            fig.canvas.draw()
            for item in fig.texts:
                box = item.get_window_extent().transformed(fig.transFigure.inverted())
                if box.x1 > 0.955 or box.x0 < 0.04:
                    print(f"Page {i}: check right edge {box.x1:.3f} {item.get_text()}")
            pdf.savefig(fig)
            plt.close(fig)
