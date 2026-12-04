# Auditing differential privacy in machine learning

**What survives a closer audit of a strong model score or an unsuccessful privacy attack?** I revisited my MSc insurance benchmark to test whether its main result depended on a billing proxy, what useful prediction remained under DP-SGD, and how much membership leakage the original experiment could detect.

[**Read the working paper (PDF)**](paper/insurance-working-paper/working_paper.pdf) · [LaTeX and figures](paper/insurance-working-paper/) · [Release validation](docs/PORTFOLIO_RELEASE_VALIDATION.md)

| Investigation | Main finding | Supporting evidence |
| --- | --- | --- |
| **Prediction and feature availability** | Best mean smoker prediction ROC-AUC fell from **0.993** with billed charges to **0.537** without them. Within gradient boosting the drop was **0.993 → 0.528**. Charges were highly informative on this table and would be unavailable for the intended early prediction. | [Five-seed benchmark](reports/benchmark_report.md) |
| **Privacy and predictive utility** | On the corrected high-cost task, DP-SGD reached **0.933** mean ROC-AUC at achieved **ε = 0.493**, compared with **0.953** for histogram gradient boosting. At achieved ε = 1.998 and 5.996 it reached 0.944 and 0.945. | [Benchmark tables and intervals](reports/benchmark_report.md) |
| **Membership inference and power** | Across **576 fits**, the prespecified attack comparison at ε ≈ 8 did not establish an improvement. Paired **ΔAUC +0.0015**, 95% CI **[−0.0022, +0.0052]**. Both attacks detected a small aggregate signal under DP-SGD at ε ≈ 8 and 2. Low-FPR performance gave weak evidence for identifying individual members. | [Prospective protocol](docs/LIRA_VALIDATION_PROTOCOL.md) · [Aggregate results](reports/lira_validation/v1/summary.csv) |

The methodological work was to audit feature availability, reconstruct the target on training folds, check the boundary of the privacy accounting, and design a membership experiment sensitive to small effects. The earlier three-seed attack study’s finite-ε non-detection was power-limited. In the later design, the simpler attack already detected the signal. The [statistical review](docs/STATISTICAL_REVIEW.md) records the sensitivity analysis and the limits on comparing the two designs.

**Methods and stack.** Python, NumPy, pandas, SciPy, scikit-learn, PyTorch, Opacus and Matplotlib. Five repeated seeds with Student’s *t* intervals for utility. For the attack study, 16 randomised targets and 128 shadow models per condition, paired target-level intervals, an exact sign-flip calculation and Holm-adjusted detection tests.

## Reading the results

- **Utility:** The high-cost label is defined by the training-partition median. Charges are excluded from predictors. Seed intervals describe variation under repeated splits and fits on one table. The DP and ordinary neural recipes differ in optimisation and training schedule as well as clipping, sampling and noise.
- **Privacy:** The original benchmark accountant covers one prepared feature/label tuple per fit at δ = 10⁻⁵. Its fitted preprocessing and threshold are outside that budget. The prospective membership study uses a fixed public encoding and cutoff. Its budgets also apply per fit. The collection of models and research outputs has no composed privacy guarantee.
- **Membership:** Attack AUC measures ranking of members and non-members. About 0.53 attack AUC reflects a small detectable association in this design, compatible with the accounted budget. Mean TPR at the 1% false-positive ceiling was about 1.1–1.5% in the DP-SGD conditions.
- **Status:** Independent working paper, December 2026. The insurance table is a small teaching benchmark with uncertain population provenance. The paper is unreviewed and has no external replication.

## Reproduce the summaries

From the repository root:

    python -m pip install -e .
    python paper/insurance-working-paper/make_figures.py

This recomputes the figures and headline intervals, sign-flip test and detection statistics from committed run-level and target-level outputs. It requires no raw rows and no model training. See the [paper build and evidence map](paper/insurance-working-paper/README.md) for LaTeX and the original workflows. The [data and artefact audit](docs/DATA_RELEASE_AUDIT.md) records source acquisition, terms and the status of historical record-level outputs.

## Other research and the audit trail

The [ACS census income configuration-selection manuscript](paper/submission/review_manuscript.pdf) addresses a separate question on U.S. Census data. Its [evidence register](paper/submission/CLAIM_EVIDENCE.md) and [reproduction record](paper/submission/REPRODUCTION.md) remain with that work. The [historical README](docs/HISTORICAL_REPOSITORY_README.md), [publication status](docs/PUBLICATION_STATUS.md), [September stage findings](reports/publication_stage/FINDINGS.md) and [archived dissertation-era paper](paper/archive/) preserve the development record.
