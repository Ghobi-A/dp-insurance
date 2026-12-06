"""Render release figures and verify headline statistics from frozen outputs.

Run from any directory with the benchmark's base dependencies installed.
No training, individual-level inputs or model files are required.
"""

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = ROOT / "reports"
BENCH = REPORTS / "generated"
LIRA = REPORTS / "lira_validation" / "v1"

INK = "#17283a"
TEAL = "#00766f"
BLUE = "#315889"
MUTED = "#546579"
ZERO = "#657383"
GRID = "#e5eaf0"
BASELINE = "raw_loss|per_example|K=22"
PRIMARY = "logit_confidence|per_example|K=128"
CONDITIONS = {
    "nonprivate": "Non-private",
    "clip_only": "Clipping + sampling",
    "dp_eps8": "DP-SGD, ε ≈ 8",
    "dp_eps2": "DP-SGD, ε ≈ 2",
}


def t_interval(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    margin = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return np.array([mean, mean - margin, mean + margin])


def verified_results():
    runs = pd.read_csv(BENCH / "tidy_results.csv").query("metric == 'roc_auc'")
    summary = pd.read_csv(BENCH / "summary.csv").query("metric == 'roc_auc'")
    json_results = json.loads((LIRA / "results.json").read_text())
    manifest = json.loads((LIRA / "run_manifest.json").read_text())
    inventory = json.loads((LIRA / "artifact_inventory.json").read_text())
    assert manifest["protocol_hash"] == inventory["protocol_hash"] == json_results["protocol_hash"]
    assert manifest["data_sha256"] == inventory["data_sha256"] == json_results["data_sha256"]
    assert manifest["pilot"] is inventory["pilot"] is json_results["pilot"] is False
    protocol = manifest["protocol"]
    assert protocol["n_records"] == 1338
    assert (protocol["n_targets"], protocol["n_shadows"], protocol["train_size"]) == (16, 128, 669)
    assert inventory["counts"] == {"valid": 576, "missing": 0, "invalid": 0}
    assert len(inventory["models"]) == len(set(
        (model["condition"], model["model_index"]) for model in inventory["models"]
    )) == 576
    for condition in CONDITIONS:
        assert sorted(model["model_index"] for model in inventory["models"]
                      if model["condition"] == condition) == list(range(144))

    benchmark = {}
    for key, group in runs.groupby(["task", "model", "epsilon"]):
        task, model, epsilon = key
        saved = summary[(summary.task == task) & (summary.model == model)
                        & (summary.epsilon == epsilon)].iloc[0]
        assert sorted(group.seed) == list(range(5))
        calculated = t_interval(group.value)
        np.testing.assert_allclose(calculated, saved[["mean", "ci_lower", "ci_upper"]].astype(float))
        benchmark[key] = calculated

    per_target = pd.read_csv(LIRA / "per_target.csv")
    saved = pd.read_csv(LIRA / "summary.csv").set_index(["condition", "config"])
    attacks = {}
    contrasts = {}
    adjusted = {}
    signs = np.array(list(itertools.product((-1, 1), repeat=16)), dtype=np.int8)
    for condition in CONDITIONS:
        for attack in (BASELINE, PRIMARY):
            subset = per_target[(per_target.condition == condition) & (per_target.config == attack)]
            subset = subset.sort_values("target")
            assert list(subset.target) == list(range(16))
            assert (subset[["n_members", "n_nonmembers"]] == 669).all().all()
            assert (subset["false_positives_allowed_at_0.01"] == 6).all()
            assert (subset["false_positives_allowed_at_0.001"] == 0).all()
            auc = t_interval(subset.auc)
            tpr = t_interval(subset["tpr_at_0.01"])
            row = saved.loc[condition, attack]
            np.testing.assert_allclose(auc, row[["mean_auc", "auc_ci_low", "auc_ci_high"]])
            np.testing.assert_allclose(tpr, row[["mean_tpr_at_1pct", "tpr_ci_low", "tpr_ci_high"]])
            stouffer_z = ((subset.auc - 0.5) / np.sqrt(1339 / (12 * 669**2))).sum() / 4
            p_value = norm.sf(stouffer_z)
            np.testing.assert_allclose(p_value, row.stouffer_p, atol=0)
            attacks[condition, attack] = (auc, tpr, subset.auc.to_numpy(), p_value)

        difference = attacks[condition, PRIMARY][2] - attacks[condition, BASELINE][2]
        interval = t_interval(difference)
        statistic = abs(difference.sum())
        p_value = np.mean(abs(signs @ difference) >= statistic - 1e-12)
        row = json_results["conditions"][condition]["paired_primary_minus_baseline_auc"]
        np.testing.assert_allclose(interval, [row["mean"], row["ci_low"], row["ci_high"]])
        np.testing.assert_allclose(p_value, row["signflip_p_two_sided"])
        contrasts[condition] = (interval, p_value)

    for attack in (BASELINE, PRIMARY):
        ordered = sorted(CONDITIONS, key=lambda condition: attacks[condition, attack][3])
        running = 0
        for index, condition in enumerate(ordered):
            running = min(1, max(running, (4 - index) * attacks[condition, attack][3]))
            np.testing.assert_allclose(
                running, saved.loc[(condition, attack), "stouffer_p_holm_across_conditions"], atol=0
            )
            adjusted[condition, attack] = float(running)

    return benchmark, attacks, contrasts, adjusted, json_results["conditions"]


def errorbar(ax, x, y, interval, *, horizontal=False, colour=TEAL, label=None):
    mean, lo, hi = interval
    error = np.array([[mean - lo], [hi - mean]])
    ax.errorbar(x, y, xerr=error if horizontal else None, yerr=None if horizontal else error,
                fmt="o", color=colour, capsize=4, lw=1.6, markersize=6, label=label, zorder=3)


def finish(fig, name):
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        metadata = {"Date": None} if extension == "svg" else None
        if extension == "pdf":
            metadata = {"CreationDate": None, "ModDate": None}
        output = folder / f"{name}.{extension}"
        fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.18,
                    facecolor="white", metadata=metadata)
        if extension == "svg":
            lines = output.read_text(encoding="utf-8").splitlines()
            output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def horizontal_chart(size):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.grid(axis="x", color=GRID)
    ax.tick_params(axis="y", length=0, pad=8)
    return fig, ax


def render():
    benchmark, attacks, contrasts, adjusted, conditions = verified_results()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID,
        "svg.fonttype": "path", "svg.hashsalt": "insurance-working-paper", "pdf.fonttype": 42,
        "legend.frameon": False,
    })

    with_charges = "smoker_with_charges_legacy"
    without_charges = "smoker_without_charges"
    proxy = [
        ("Gradient boosting\nWith charges", benchmark[with_charges, "gradient_boosting", np.inf]),
        ("Gradient boosting\nWithout charges", benchmark[without_charges, "gradient_boosting", np.inf]),
        ("Logistic regression\nWithout charges", benchmark[without_charges, "logistic", np.inf]),
    ]
    fig, ax = horizontal_chart((6.4, 2.5))
    ax.axvline(0.5, ls="--", lw=1, color=ZERO)
    for y, (_, interval) in enumerate(proxy):
        errorbar(ax, interval[0], y, interval, horizontal=True, colour=BLUE if y == 0 else TEAL)
        offset = -10 if y == 0 else 12
        ax.annotate(f"{interval[0]:.3f}", (interval[0], y), xytext=(offset, 9),
                    textcoords="offset points", ha="right" if y == 0 else "left")
    ax.set(yticks=range(3), yticklabels=[label for label, _ in proxy], xlim=(0.45, 1.02),
           ylim=(2.45, -0.55), xlabel="Smoker prediction ROC-AUC")
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    finish(fig, "01-proxy-dependence")

    dp = sorted((epsilon, interval) for (task, model, epsilon), interval in benchmark.items()
                if task == "high_cost" and model == "dpsgd")
    reference = benchmark["high_cost", "gradient_boosting", np.inf]
    fig, ax = plt.subplots(figsize=(6.4, 2.6), layout="constrained")
    ax.grid(axis="y", color=GRID)
    ax.axhspan(reference[1], reference[2], color=BLUE, alpha=0.11)
    ax.axhline(reference[0], ls="--", color=BLUE, lw=1.2)
    ax.text(4.0, reference[0] + 0.001, "Non-private HGB  0.953", ha="center", va="bottom",
            fontsize=9, color=BLUE)
    for epsilon, interval in dp:
        errorbar(ax, epsilon, interval[0], interval)
        ax.annotate(f"{interval[0]:.3f}", (epsilon, interval[0]), xytext=(9, -5),
                    textcoords="offset points", color=TEAL)
    ax.set(xlim=(-0.1, 6.65), ylim=(0.901, 0.972), xlabel="Achieved ε at δ = 10⁻⁵",
           ylabel="High-cost prediction ROC-AUC")
    ax.set_xticks([item[0] for item in dp], [f"{item[0]:.2f}" for item in dp])
    ax.set_yticks([0.91, 0.93, 0.95, 0.97])
    finish(fig, "02-privacy-utility")

    fig, ax = horizontal_chart((6.4, 2.65))
    ax.axvline(0.5, ls="--", lw=1, color=ZERO)
    for y, condition in enumerate(CONDITIONS):
        for offset, attack, colour, label in (
            (-0.14, BASELINE, BLUE, "Baseline LiRA"),
            (0.14, PRIMARY, TEAL, "Primary LiRA"),
        ):
            interval = attacks[condition, attack][0]
            errorbar(ax, interval[0], y + offset, interval, horizontal=True, colour=colour,
                     label=label if y == 0 else None)
    ax.set(yticks=range(4), yticklabels=list(CONDITIONS.values()), xlim=(0.49, 0.59),
           ylim=(3.4, -0.5), xlabel="Membership-inference ROC-AUC")
    ax.legend(loc="lower right", fontsize=9)
    finish(fig, "03-membership-auc")

    fig, ax = horizontal_chart((6.4, 1.72))
    ax.axvline(0, ls="--", lw=1, color=ZERO)
    interval, p_value = contrasts["dp_eps8"]
    errorbar(ax, interval[0], 0, interval, horizontal=True)
    ax.set(yticks=[], ylim=(-0.6, 0.65), xlim=(-0.0045, 0.007), xticks=[-0.004, 0, 0.004, 0.006],
           xlabel="Paired ΔAUC (primary − baseline)")
    ax.text(0.0067, 0.46, f"{interval[0]:+.4f} [{interval[1]:+.4f}, {interval[2]:+.4f}]"
            f"   ·   p = {p_value:.2f}", ha="right", va="center", fontsize=10)
    finish(fig, "04-primary-contrast")

    for label, interval in proxy:
        print(label.replace("\n", " / "), interval.round(6))
    for epsilon, interval in dp:
        print(f"Utility DP ε={epsilon:.6f}", interval.round(6))
    for condition in CONDITIONS:
        for attack in (BASELINE, PRIMARY):
            auc, tpr, _, _ = attacks[condition, attack]
            print(condition, attack, "AUC", auc.round(6), "TPR@1%", tpr.round(6),
                  f"Holm p={adjusted[condition, attack]:.3g}")
        print(condition, "ΔAUC", contrasts[condition], "ε",
              conditions[condition]["achieved_epsilon_min_max"])


if __name__ == "__main__":
    render()
