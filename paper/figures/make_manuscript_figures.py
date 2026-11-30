"""Draw the manuscript figures from committed study artefacts.

Reads only saved results; trains nothing and writes nothing under reports/.
Every plotted value also appears in Table 2 or Table 3 of the manuscript.

    python paper/figures/make_manuscript_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports" / "configuration_selection"
OUT = Path(__file__).resolve().parent

# Categorical slots 1-3 of the reference palette, in fixed order (validated:
# CVD and normal-vision separation pass; contrast relief is the paper's tables
# and the zero labels below).
SERIES = {"point": "#257de0", "sandwich": "#f47230", "concentration": "#00b894"}
TEXT, GRID = "#333333", "#d9d9d9"

POLICIES = [
    ("standard_c1_source", "Fixed\nC=1"),
    ("standard_c5_source", "Fixed\nC=5"),
    ("standard_joint_source", "Joint\nC=1/5"),
    ("auto_s_source", "AUTO-S"),
    ("combined_source", "All,\nsource"),
    ("combined_shift", "All,\nshift"),
]


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=7.5)


def clipping_comparison() -> Path:
    summary = pd.read_csv(REPORT / "clipping_comparison.csv")
    summary = summary[summary.safety_margin.eq(0)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    width = 0.26
    for ax, representation in zip(axes, ("hashed", "digits")):
        x = np.arange(len(POLICIES))
        for offset, (rule, colour) in enumerate(SERIES.items()):
            part = summary[(summary.representation == representation)
                           & (summary.bound_rule == rule)].set_index("policy")
            values = part.loc[[p for p, _ in POLICIES], "successful_yield"].to_numpy()
            xs = x + (offset - 1) * width
            ax.bar(xs, values, width, color=colour, edgecolor="white", linewidth=1.0,
                   label=rule)
            for xi, value in zip(xs, values):
                if value == 0:  # abstention would otherwise be invisible
                    ax.text(xi, 0.015, "0", ha="center", va="bottom", fontsize=6, color=TEXT)
        ax.set_xticks(x, [label for _, label in POLICIES])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{representation.capitalize()} representation", fontsize=9, color=TEXT)
        _style(ax)
    axes[0].set_ylabel("Successful yield (of 20 cases)", fontsize=8, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = OUT / "clipping_comparison.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def calibration() -> Path:
    cal = json.loads((REPORT / "calibration_followup.json").read_text())
    scenarios = cal["scenarios"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    x = np.arange(len(scenarios))
    for offset, rule in enumerate(("sandwich", "concentration")):
        values = np.array([s["methods"][rule]["simultaneous_coverage"] for s in scenarios])
        ci = np.array([s["methods"][rule]["coverage_ci95"] for s in scenarios])
        xs = x + (offset - 0.5) * 0.32
        ax.bar(xs, values, 0.3, color=SERIES[rule], edgecolor="white", linewidth=1.0,
               label=rule)
        ax.errorbar(xs, values, yerr=np.stack([values - ci[:, 0], ci[:, 1] - values]),
                    fmt="none", color=TEXT, capsize=3, linewidth=0.8)
    ax.axhline(cal["nominal_simultaneous_coverage"], color=TEXT, linestyle="--",
               linewidth=0.8, label="nominal 0.95")
    ax.set_xticks(x, [f"prevalence {s['class_prevalence']:.2f}\n{s['n_households']} households"
                      for s in scenarios])
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("Simultaneous coverage", fontsize=8, color=TEXT)
    _style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False,
              fontsize=8)
    fig.tight_layout()
    path = OUT / "calibration_followup.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


if __name__ == "__main__":
    for written in (clipping_comparison(), calibration()):
        print(written.relative_to(ROOT))
