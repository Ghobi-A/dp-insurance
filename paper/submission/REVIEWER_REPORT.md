# Pre-release scientific review of the ACS decision-audit manuscript

**Date:** 30 November 2026.
**Manuscript:** `paper/proxy_shift_manuscript.md` and the PDF built from it,
`paper/submission/review_manuscript.pdf`.

**Status of this review.** It was prepared with AI assistance (Claude Code) at
the repository owner's request, acting as a critical reviewer in differential
privacy, statistical inference and empirical ML. It is **not** an independent
human expert review and does not replace one. The LiRA/membership-inference
work in this repository is out of scope and is not discussed in the
manuscript.

## Summary assessment

The empirical work is careful. It has frozen-before-scoring decisions, matched
controls, saved per-model accounting and a decision endpoint that counts
abstention honestly. Every number in the revised manuscript was recomputed
from committed per-row artefacts (`CLAIM_EVIDENCE.md`, 80 claims).

Every stage was rerun in a different software environment. The synthetic
stages and the 2018 ACS pilot reproduced bit-exactly. The 2017 stages
reproduced every decision, with numeric differences of at most 2.3e-6.
Recomputing all 80 claims from the rerun outputs changes none of them. This
was a computational rerun within the same AI-assisted workflow; no external
researcher has reproduced the study.

The previous draft's main weakness was framing, not arithmetic. Its headline
contrast (joint search 20/20 versus a restricted baseline 0/20 or 1/20) was
reported without the three conditions that produce it:

1. the baseline is the clipping norm the pilot had already shown to sit near
   the tolerance;
2. under bounds the baseline is charged the full search's 360-endpoint
   Bonferroni family;
3. a single fixed recipe at norm 5 already achieves full yield.

Its privacy scope also left ambiguous whether the recommendation procedure
carries the candidate's ε. The revision corrects both and adds two facts from
the saved data: yield differences are driven by abstention, and shift-aware
validation sometimes selects a weaker ε.

**Verdict.** With the revisions, the manuscript is a defensible public
preprint of a narrow empirical audit with negative and replication-type
findings, provided the author completes the checklist. It is not a methods
paper, and novelty beyond known clipping/hyperparameter sensitivity is modest:
the decision endpoint, not the phenomenon.

## Verified technical points (no change needed)

* **DP-SGD normalization.** The loss is a batch mean; Opacus recovers
  per-example gradients, clips them, adds noise and divides the noisy sum by
  the expected batch size. That is the form required for the Poisson
  add/remove RDP guarantee. Empty batches still step and are accounted.
  Achieved ε ≤ requested in every fit; δ = 10⁻⁵.
  Source: `src/dp/proxy_shift.py::train_model`, accounting manifests.
* **AUC uncertainty.** DeLong placement influences, household cluster sums,
  sandwich variance with a G/(G−1) factor and one-sided t quantiles at
  α/M with G−1 df are implemented correctly (`src/dp/auc_uncertainty.py`).
  Paired gaps use paired influences.
* **Concentration bound.** The per-household sensitivity
  $c_h = p_h/P + n_h/N - p_h n_h/(PN)$ is correct: it counts the
  positive–negative pairs touching household h, without double counting
  within-household pairs. The McDiarmid radius for range [0,1] (AUC) and
  [−1,1] (gap) and the within-pair bias bounds w and 2w are correct under the
  stated conditional assumptions (`src/dp/cluster_concentration.py`).
* **Exact paired yield interval.** Bonferroni over two Clopper–Pearson
  intervals, each at level 1 − α/2, gives conservative simultaneous coverage
  of $p_{win} - p_{loss}$ (`src/dp/selection_inference.py`).
* **Primary synthetic test.** Recomputed from per-seed rows: paired mean
  0.008275, t-interval [0.004092, 0.012458], p = 0.000556. Planning: with SD
  0.0088 and effect 0.01, the normal approximation gives 7 seeds for 80% power;
  20 were run. The observed SD (0.0089) matched planning.
* **Calibration arithmetic.** Monte Carlo SEs, exact binomial intervals and
  the lower limits of about 0.982 for 199/199 and 200/200 are correct.
* **External test isolation.** Choices are written to disk and re-read before
  `load_test()` is first called (`src/dp/configuration_selection.py::run`).

## Issues found in the previous draft

Severity: **critical** = false, unverifiable or misleading as written;
**major** = materially changes interpretation; **minor** = presentation or
accuracy of detail. "Fixed" means fixed in this revision.

### Critical

1. **Unverifiable provenance hashes (fixed).** The draft cited `1feb9fe` as
   the pre-run commit of the confirmation protocol. That commit, and
   `a26e831`, `e586e54` and `46e0454` cited in the findings, do not exist in
   any public branch. The confirmation protocol first appears publicly in
   `e2078e0`, together with its results.
   *Fix:* the manuscript cites only public commits. It states that the
   replication (`3871f7c` before `fd97b5b`) and supplement (`9fe7889` before
   `5547134`) protocols publicly precede their results. It states that the
   confirmation's prospective order rests on a local record. The verifier
   checks this commit order.
   *Remaining:* `reports/publication_stage/FINDINGS.md`,
   `reports/configuration_selection/FINDINGS.md` and
   `docs/PUBLICATION_STATUS.md` still mention the local hashes. They are
   historical reports and were not rewritten.
2. **Headline contrast reported without its conditions (fixed).** The
   abstract said joint search succeeds in 20/20 "compared with zero or one for
   a restricted epsilon-only baseline". It did not say that those baseline
   numbers are for the bounded rule. The point baseline succeeds in 10/20 and
   17/20. The baseline norm was known from the pilot to be near the
   tolerance: clipping gap 0.02884 against 0.03. The bounded baseline also
   carries a 360-endpoint family built for a 12-candidate search. The
   supplement shows fixed norm 5 reaching 20/20 and 19/20.
   *Fix:* the abstract, Section 5.3 and the Discussion ("Why the primary
   contrast is large") state all of this; the primary result is reported
   unchanged.

### Major

3. **Privacy scope of the recommendation (fixed).** The draft said the
   accountant "does not account for … public evaluation/selection". A DP
   reader needs this explicit:
   * the selection rule consumes a non-private reference trained on the same
     records, and all candidates' validation AUCs;
   * the recommended ε is therefore not an end-to-end guarantee of the
     procedure as a practitioner would run it on private data [7,12,13];
   * the per-record guarantee is conditional on the realized 3,000-row
     cohort, because household permutation and truncation are not stable
     under adding or removing a person in the archive.
   *Fix:* new Section 3 ("Privacy scope"). It separates prepared-record from
   raw-record adjacency (they coincide within the cohort because the encoding
   is fixed and public) and per-candidate accounting from jointly private
   selection.
4. **Abstention, not transport failure, drives yield (fixed).** In the saved
   cases, all 915 selected bounded policy outcomes passed both test states.
   These are strongly correlated outcomes from 40 seed cases, not
   independent observations, and the manuscript says so. Under
   point estimates at margin 0, 4/154 selected digit cases failed and 0/136
   hashed. The draft never said this, so readers could infer that held-out
   shift caused failures. *Fix:* reported in the abstract, 5.3 and 6.
5. **Shift-aware conclusion qualified (fixed).** The replication shows no
   shift-aware gain. The supplement's digit representation shows one case of
   20, interval [−0.1961, 0.2793]. The abstract and discussion now state both,
   instead of an unqualified "added nothing".
6. **Shift-aware validation can cost privacy (fixed; newly reported).**
   Source-only joint search chose ε = 2 in 40/40 cases; shift-aware joint
   search chose ε = 8 in 3 hashed and 4 digit cases, with no yield gain.
   This is a descriptive observation from frozen choices, not a tested
   contrast.
7. **Missing primary references (fixed).** DP-SGD, RDP, Opacus, DeLong,
   Obuchowski (clustered ROC), McDiarmid and Clopper–Pearson were uncited or
   cited through secondary sources (Ying et al. tutorial; Warnke).
   Honest/private hyperparameter selection was missing: Mohapatra et al.
   (AAAI 2022), Liu & Talwar (STOC 2019). So were practical guidance
   (Ponomareva et al., JAIR 2023) and strong simple private baselines (Tramèr
   & Boneh, ICLR 2021). *Fix:* added with verified bibliographic details.
8. **Main replication results were prose only (fixed).** *Fix:* new Table 2
   gives point and bounded outcomes for the primary policies in both
   representations.
9. **Non-manuscript content in the manuscript (fixed).** The draft opened
   with the MSc relationship and contained project-management text ("Before
   submission, assess…", "No automated script can guarantee…", venue
   speculation). It also had repository-relative links that are dead in a PDF.
   *Fix:* project-management text removed. Research continuity is retained as
   a short Introduction paragraph; publication declarations are separate.
10. **Matched candidates are not independent (fixed).** All fits in a seed
   share initialization, Poisson batches and the noise seed. That is good for
   paired comparison but means candidates are not independent draws. The
   unit of replication is the seed. *Fix:* stated in 4.1 and 4.5.
11. **Conclusions depend on the frozen tolerance (reported; post hoc).** A
   re-analysis of the saved metrics
   (`research/configuration_selection/constraint_sensitivity.py`) reapplies
   the selection rule for τ ∈ {0.02, 0.03, 0.05} and f ∈ {0.65, 0.70, 0.75}.
   It reproduces the committed decisions exactly at τ = 0.03, f = 0.70. The
   floor never binds. At τ = 0.05 the fixed baseline recovers (13–20/20). At
   τ = 0.02 selected models do fail externally, and shift-aware search is
   never worse than source-only, with paired gains of 0 to +0.15, all
   intervals including 0. So "yield comes from abstention" and "no
   shift-aware gain" hold at the frozen tolerance only. *Fix:* new Table 3
   and paragraph in 5.3, abstract qualification, Discussion and Limitations;
   all labelled post hoc and exploratory.

### Minor

11. Bagdasaryan et al. was missing co-author Poursaeed and its venue (NeurIPS
    2019). Fixed.
12. Jiang et al. is confirmed as *2025 IEEE Symposium on Security and Privacy*,
    pp. 3931–3949, using the IEEE S&P programme and DBLP's conference record.
    Manuscript reference [18] has been corrected from a 2024 preprint citation.
13. The calibration figure's legend overlapped the concentration bars. The
    supplementary figure lacked fixed norm 5. *Fix:* vector figures redrawn
    from committed data by `paper/figures/make_manuscript_figures.py`;
    `reports/` figures are unchanged.
14. Pandoc numbered tables automatically, which collided with manual labels
    ("Table 2: Table 1."). Fixed.
15. The AZ/NV private AUCs (0.82875/0.81291) were not labelled as norm 5.
    Fixed.
16. The page header read "Research draft – not submitted, 1 October 2026", and
    "Anonymous authors" stood in for author names in a non-anonymous preprint.
    Updated to a dated preprint header. The manuscript now identifies
    Ghobikan Aravindan using the 2023 dissertation title page, while retaining
    the current-affiliation confirmation requirement.
17. A grammar error in the uncertainty paragraph ("Variance sums record
    influences … then uses"). Rewritten.
18. Regenerating committed SVG/PNG figures with matplotlib 3.11 changes
    bytes, although the underlying CSV/JSON regenerate identically. The
    pinned runtime is matplotlib 3.10.8. Not a defect; noted for
    reproducers.

## Research continuity with the 2023 MSc dissertation

The author asked for a continuity audit against their MSc dissertation. The
mapping and the verified page references are in `RESEARCH_CONTINUITY.md`.

* **Added.** One 154-word Introduction paragraph cites the dissertation [8].
  It states the dissertation's planned but uncompleted DP-SGD and Rényi DP
  work, and its RDP parameter-tuning future-work item.
* **Distinguished.** It marks the earlier unaccounted input-perturbation
  experiments as different from the accounted DP-SGD used here. It states
  that the uncertainty-aware, shift-tested decision audit is new: the
  dissertation contains no distribution shift and no validation-constrained
  selection.
* **References.** Two primary references were taken from the dissertation's
  bibliography and re-verified: Dwork et al. TCC 2006 and EUROCRYPT 2006,
  for the DP definitions. Blanco-Justicia et al. was checked against its full
  text and placed in related work as a critique of utility-first budget
  choice, which is the practice audited here.
* **Excluded.** Dissertation definitions (δ as a breach probability;
  "exponential noise" as the exponential mechanism), results, figures,
  healthcare case studies and model theory are not used. The reasons are in
  the mapping.

## Open issues the revision cannot resolve

These need the author, an external expert or new work. None of them, by the
user's constraints, justifies a new experiment for this preprint.

* **External expert review.** A DP researcher and a statistician should read
  Sections 3–4. They should check the cluster-influence approximation,
  whether the concentration assumptions are meaningful for ACS households,
  and whether the decision endpoint teaches enough beyond known tuning
  effects.
* **Novelty and reader interest.** Search found no study with the same
  endpoint. That is non-detection, not proof of absence. The contribution is
  a measured decision consequence and a negative result, not a phenomenon.
  Whether that is interesting enough for a journal is an editorial judgment.
* **Design dependence of the primary contrast.** The baseline norm was chosen
  with knowledge of the pilot. That cannot be undone; the revision makes it
  explicit.
* **Supplement is post hoc.** It was designed after replication outcomes were
  known. Its labelling as supplementary must stay.
* **Generality.** One task, one source state, two years, a small fixed grid,
  and AUTO-S was not retuned. No claim beyond these splits is supported.
* **Inference.** No useful calibrated certification exists here: the sandwich
  undercovers in a rare-label scenario, and the concentration bound abstains.
  The paper reports this as a finding and must not be read as offering a
  selector.
* **Declarations.** The author name is source-verified against the 2023 MSc
  dissertation. Current affiliation, co-authorship, contributions, funding,
  conflicts, final venue-compliant AI disclosure and MSc deposit status remain
  for the author. The AI-use statement is concise but retains all material
  activity categories (design, implementation, analysis, manuscript preparation).

## Statistical and privacy checklist

| Item | Finding |
|---|---|
| Experimental unit | Seed (cohort/RNG replicate on fixed archives). Not states or populations; two test states share a model. Correctly handled in all inference. |
| Independence | Seeds are independent RNG streams; candidates within a seed are matched. Test cohorts are redrawn from the same archives across seeds, so intervals are conditional on archives. |
| Multiplicity | One primary contrast per prospective stage. Bonferroni over the 360-endpoint family for validation bounds; descriptive supplementary contrasts unadjusted and labelled. |
| Uncertainty | Primary synthetic t-interval valid. Replication t summary degenerate (disclosed); supplementary exact interval conservative. Validation AUC bounds asymptotic; undercover in rare-label case. |
| Model selection | Validation-only; external tests loaded after choices are frozen; margins fixed in advance; reference chosen on source validation only. |
| Negative results | Shift-aware, proxy-stress and AUTO-S non-improvements reported with intervals; no equivalence claimed. |
| Privacy accounting | Per-candidate RDP, Poisson add/remove, person-row within realized cohort. Not: cohort construction, households, selection, reference, research release. |

## Reproduction

A computational rerun of the repository's code within the same AI-assisted
workflow, not an independent external reproduction. Details: `REPRODUCTION.md`.

| Stage | Rerun here | Result |
|---|---|---|
| Synthetic development (160 fits) | yes | metrics/decisions identical (max abs diff 0) |
| Synthetic confirmation (120 fits) | yes | metrics/decisions identical; primary result equal to ~1e-17 |
| Marginal interval calibration | yes | identical |
| ACS 2018 pilot (40 fits) + bootstrap | yes | identical, including all 25 Census archive checksums |
| Complete-family calibrations (2) | yes | identical |
| ACS 2017 replication (840 fits, both representations) | yes | every selection/abstention/success identical; primary results identical; numeric fields within 2.3e-6 |
| AUTO-S supplement (400 fits) | yes | every decision identical; numeric fields within 1.3e-6 |
| All 80 manuscript claims, recomputed from rerun outputs | yes | unchanged at printed precision |
| Committed summaries from saved runs | yes | CSV/JSON/MD byte-identical; figures differ only by matplotlib version |
| Test suite | yes | 469 passed on `main` (including slow tests) |

Environment: Python 3.11.18, torch 2.15.0 (PyPI wheel; the CPU index was
not reachable), Opacus 1.6.0, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1.
This differs from the pinned runtime (Python 3.12, torch 2.14.1+cpu, numpy
2.3.5), so exact agreement here is evidence of cross-environment stability,
not a guarantee.

## Venue options (none implies suitability or acceptance)

| Route | Fit | Notes |
|---|---|---|
| arXiv (cs.LG; cross-list cs.CR, stat.ML) | Immediate public preprint | Needs final author information. First-time submitters may need endorsement. The abstract is within the 1,920-character limit. |
| TMLR | Plausible | Its criteria emphasise supported claims and reader interest over novelty, and it accepts careful empirical/negative studies. It requires anonymised submission with its style file. |
| Negative-result or "I Can't Believe It's Not Better"-style workshops at ML conferences | Good fit for the negative findings | Check that a workshop is running in the target cycle and its archival policy. |
| Privacy-ML workshops (e.g. TPDP) | Possible | More theory-leaning; frame as an empirical decision audit. |
| Journal of Data-centric Machine Learning Research (DMLR) | Possible if reframed as a benchmark | Would need the benchmark artefacts packaged as a reusable resource. |

Not recommended: venues requiring a new mechanism or method, and replication
journals that require an original published study to reproduce.
