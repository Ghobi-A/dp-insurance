# Insurance working paper | Release validation

**Date** 4 December 2026

**Evidence baseline** [dp-insurance dd3817aa](https://github.com/Ghobi-A/dp-insurance/tree/dd3817aa30d190fd11cdd6aab8905213fb2761eb)

**Portfolio baseline** [Portfolio 392ab62](https://github.com/Ghobi-A/Portfolio/commit/392ab62)

## Headline claim checks

| Claim | Verified result and unit |
| --- | --- |
| Charges proxy | Best observed smoker prediction mean ROC-AUC was 0.993 [0.991, 0.994] with charges (histogram gradient boosting) and 0.537 [0.489, 0.584] without charges (logistic regression). In the same boosting family the no-charges mean was 0.528 [0.500, 0.557]. The same-family ablation and best-observed recipe comparison are both shown. Intervals are over five seeds. |
| Corrected prediction | The label uses the training-set median and charges are omitted from inputs. Histogram gradient boosting had the highest observed non-private mean, 0.953 [0.941, 0.966]. At achieved ε = 0.492604, 1.997937 and 5.996400, DP-SGD scored 0.933 [0.909, 0.957], 0.944 [0.927, 0.960] and 0.945 [0.928, 0.961]. Intervals are over five seeds and the samples overlap across splits. |
| Prospective membership design | Four conditions, each with 16 targets and 128 shadows, 576 fits in total. Each target has 669 members and 669 non-members. Both private conditions use Poisson sampling at 1/11 for 4,400 steps. Achieved ε was 7.995358559 and 1.992852199 at δ = 10⁻⁵. |
| Primary comparison | The primary variant's target-level paired gain at ε ≈ 8 was +0.0014734 AUC, 95% CI [−0.0022469, +0.0051937], two-sided sign-flip p = 0.3755188. The predeclared criterion of an interval above zero failed. The comparison changed the statistic and shadow count together. |
| Membership detection | Primary attack AUC was 0.5330 [0.5261, 0.5400] and 0.5263 [0.5189, 0.5337] at ε ≈ 8 and 2. Baseline means were 0.5316 and 0.5256. Both attacks rejected the aggregate association null in both private conditions under their respective four-condition Holm families. At a 1% FPR ceiling there were at most six false positives per target, and the two DP-SGD conditions gave mean TPRs from 1.09% to 1.49% over the two attacks. The normal-approximation detection p-values and the low-FPR rates measure different quantities. |
| Earlier non-detection | The archived finite-ε ladder never passed its frozen rule. The October model-based analysis estimated roughly 4–32% power around the observed effects under its assumptions. The later study gives affirmative conditional evidence of small aggregate association with a different design. No direct AUC improvement against the ladder is inferred. |

## Verification performed

- [Benchmark report](../reports/benchmark_report.md) regenerated from committed result tables and matched byte for byte. All 120 ROC-AUC values also matched direct recomputation from the existing prediction vectors within 10⁻¹⁵. The publication figure script independently checked repeated-seed means and t intervals.
- The original [LiRA entry point](../research/lira_real_data_study.py) inventoried and reanalysed all 576 frozen model measurements in scratch. All 576 passed identity checks. The regenerated 832 per-target and 52 overview rows matched the committed results with numeric tolerance. The figure script independently reproduced headline intervals, the combinatorial sign-flip test and the Stouffer/Holm calculations from the per-target table.
- Opacus RDP replay matched all three utility and both prospective private budgets within absolute tolerance 10⁻¹⁰ using the recorded noise scale, executed sample rate and step count. The original benchmark's ε applies to one add/remove prepared tuple per run. The prospective protocol uses a fixed public encoding and threshold. Neither accounting result covers a multi-model or record-level artefact release.
- The existing research test suite passed 468 tests. Five slow tests were deselected. No large training, extra attacks, datasets or research protocols were added. The existing default smoke workflow retains aggregate outputs and excludes its row-level prediction file from publication.
- Four A4 pages in the preprint layout compiled with pdfLaTeX and were visually inspected. Four plots use vector PDF, SVG and 300 dpi PNG. The PDF links point to the resolved project sources, dataset and bibliography. The ACS manuscript and its evidence were checked against the baseline path inventory and were excluded from the change set.
- The portfolio passed the Vite client and SSR build, prerender, static builder and 22 structural tests. The new route is standalone HTML and keeps the site's shared visual design. Chromium checks at 1,440 px and 390 px covered keyboard navigation, the paper link, four loaded figures and absence of horizontal overflow. The mobile pass disabled JavaScript. The page uses the same figure SVGs and PDF as the paper package. The standalone LaTeX package rebuilt the preprint with matching page renders, text and links.

## Superseded claims

The archived dissertation-era paper uses a different pipeline and a feature-availability assumption that does not match the early prediction scenario. Its utility conclusions should be read as historical. The completed noise ladder records the outcome of its frozen low-power rule. It cannot support absence of leakage. Older subgroup verdicts are superseded by the [status correction](PUBLICATION_STATUS.md), which distinguishes a membership-association null from an equal-leakage null. The September publication-stage and ACS results answer configuration-selection questions, so their populations and results were excluded from the insurance write-up.

## Publication decision

**Working paper and aggregate figures are ready for standalone portfolio use.** The results are descriptive and conditional on one teaching dataset and the declared attack design. The paper records the limited low-FPR sensitivity and the per-fit privacy boundary.

**Hold promotion of the existing repository as a complete public bundle.** The Kaggle download was verified byte for byte and its listed licence terms were recorded. The underlying insurance rights chain and historical record-level outputs need the owner's review. A clean aggregate-only public snapshot with acquisition instructions would provide a release path. The [data and artefact audit](DATA_RELEASE_AUDIT.md) records the scope and trade-off. The history was preserved.

Independent replication, more targets at lower FPR and external expert review could improve research generalisability. These are optional academic follow-ups for this portfolio release.
