# Insurance working paper

[Compiled PDF](working_paper.pdf) · [Editable LaTeX](working_paper.tex) · [Figures](figures/) · [Release validation](../../docs/PORTFOLIO_RELEASE_VALIDATION.md)

From the repository root, with the base Python dependencies installed:

    python paper/insurance-working-paper/make_figures.py

To recompile the paper from this directory with a standard LaTeX distribution:

    latexmk -pdf -interaction=nonstopmode -halt-on-error working_paper.tex

Tectonic also works using its default bundle:

    tectonic -X compile working_paper.tex

The four vector PDFs in the figure folder are the only local inputs required by the LaTeX source. SVG and 300 dpi PNG exports are available for web and sharing. Figure 1 compares the matched gradient-boosting recipes and the best observed no-charges model. Figure 2 shows the three achieved utility budgets plus the histogram-gradient-boosting reference. Figure 3 uses targets as the inference unit. Figure 4 shows the prospectively specified primary contrast at achieved ε ≈ 8.

## Evidence map

| Paper result | Frozen inputs |
| --- | --- |
| Five-seed utility and intervals | [Per-run metrics](../../reports/generated/tidy_results.csv), [summary](../../reports/generated/summary.csv), [accounting metadata](../../reports/generated/dpsgd_metadata.json) and [benchmark report](../../reports/benchmark_report.md) |
| 576-model design, per-target and aggregate results | [Prospective protocol](../../docs/LIRA_VALIDATION_PROTOCOL.md), [run manifest](../../reports/lira_validation/v1/run_manifest.json), [per-target metrics](../../reports/lira_validation/v1/per_target.csv) and [aggregate statistics](../../reports/lira_validation/v1/summary.csv) |
| Interpretation of earlier non-detection | [Statistical review](../../docs/STATISTICAL_REVIEW.md) and [power simulation output](../../reports/statistical_review/ladder_rule_power.json) |
| What can be shared and how to acquire data | [Data and artefact audit](../../docs/DATA_RELEASE_AUDIT.md) |

The frozen insurance benchmark and its original analysis entry points are described in the [historical research guide](../../docs/HISTORICAL_REPOSITORY_README.md). The prospective LiRA study can be reproduced from authorised local measurements or from the original frozen training protocol. The [study findings](../../docs/LIRA_VALIDATION_FINDINGS.md) record the procedure and the original run’s package versions. The [ACS manuscript](../submission/) is a separate investigation.
