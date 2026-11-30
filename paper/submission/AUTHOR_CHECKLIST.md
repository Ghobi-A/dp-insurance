# Author review checklist before a public preprint

Work through this yourself. Items marked **(you)** need your own judgment
and must not be ticked on your behalf. Nothing here posts, submits or merges
anything.

## 1. Scientific claims

- [ ] **(you)** Read the PDF end to end. Explain in your own words each claim
      in the abstract and each result in Tables 2–4.
- [ ] **(you)** Agree or disagree with the headline reading:
  - availability depends on clipping configuration and the uncertainty rule;
  - the replication shows no shift-aware gain;
  - the supplement's one-case digit gain (interval [−0.1961, 0.2793])
    establishes no benefit;
  - no calibrated certification exists here.
- [ ] **(you)** Read "Why the primary contrast is large" (Section 6) and the
      Design limitation. Confirm they describe your own design fairly.
      The baseline norm was chosen knowing the pilot, and it carries the
      360-endpoint family.
- [ ] **(you)** Confirm you are comfortable with the wording that the 915
      selected bounded outcomes are correlated policy outcomes, not
      independent observations.
- [ ] Spot-check five rows of `CLAIM_EVIDENCE.md` against the artefacts by
      hand, for example in a notebook.
- [ ] Read `REVIEWER_REPORT.md`, above all "Open issues the revision cannot
      resolve".

## 2. Mathematical and statistical methodology

Check each item yourself or ask a statistician. For each, the file to read
is listed.

- [ ] **Privacy accounting.** Poisson-subsampled Gaussian with RDP,
      add/remove adjacency. The noisy clipped sum is divided by the
      *expected* batch size, which is required for the guarantee
      (`src/dp/proxy_shift.py::train_model`). Achieved ε ≤ requested.
- [ ] **Privacy scope (Section 3).** Prepared-record and raw-record adjacency
      coincide within the realized cohort. Cohort sampling, households, the
      non-private reference, the selection and the research release are not
      private. Seeded, non-cryptographic noise is a research choice.
- [ ] **Decomposition identity (Section 4.1).** The optimization, clipping
      and noise gaps sum exactly to the total gap. They are descriptive, not
      causal.
- [ ] **AUC uncertainty (Section 4.4).**
  - DeLong placements and household cluster sums;
  - sandwich variance with a G/(G−1) factor;
  - one-sided t quantile at α/M with G−1 df;
  - Bonferroni family M = 360, common to all policies
    (`src/dp/auc_uncertainty.py`).
- [ ] **Concentration bound (Section 4.4).**
  - $c_h = p_h/P + n_h/N - p_h n_h/(PN)$;
  - McDiarmid radius r for AUC and 2r for the gap;
  - within-pair bias w and 2w.
  - Are the three assumptions plausible for ACS households? The paper says
    they may not be (`src/dp/cluster_concentration.py`).
- [ ] **Exact paired yield interval.** Bonferroni over two Clopper–Pearson
      intervals, each at level 1 − α/2 (`src/dp/selection_inference.py`).
- [ ] **Primary synthetic test.** Paired t over 20 seeds; planning gave 7
      seeds for 80% power at SD 0.0088. The interval contains the 0.01
      margin, so neither superiority nor equivalence follows.
- [ ] **Units of replication.** Seeds, not fits, environments or policy
      outcomes. Seeds redraw cohorts from fixed archives, so intervals are
      conditional on those archives.

## 3. Authorship and declarations

### Details established from the original 2023 dissertation (source-verified, not author approvals)

- **Author's full name:** Ghobikan Aravindan (title pages and signed declaration).
- **Qualification / year:** MSc in Data Science, 2023.
- **Dissertation title:** *Balancing Privacy To Utility: A Survey of Differential Privacy and Noise Mechanisms in Health Insurance Data*.
- **Historical academic institution:** City University, London, United Kingdom (printed in the original PDF); Division of Data Science, School of Science and Technology (the source repeats 'and' in the school's name; typo normalised here).
- **Original academic supervisor:** Nikos Komninos, thanked in the acknowledgement. This is **not** evidence of current co-authorship or affiliation.
- **Current affiliation:** Independent Researcher, London, United Kingdom (confirmed by the author in the subsequent manuscript-finalisation request). The institution's modern name is City St George's, University of London, following its 2024 merger; do not represent this as a current personal appointment.
- **Thesis repository status, funding, competing interests, additional authors and contributions to the new paper:** Not established by the dissertation; remain pending.


- [ ] **(you)** Confirm **Ghobikan Aravindan** as the intended author name and confirm current affiliation, any additional authors, author order and their consent. The PDF build source now uses the dissertation-verified name; current affiliation is not inferred.
- [ ] **(you)** Author contributions.
- [x] Funding: no external funding (author confirmed).
- [x] Competing interests: none (author confirmed).
- [ ] **(you)** Read the "Relationship to earlier work" paragraph and
      `RESEARCH_CONTINUITY.md`. Confirm they describe your 2023 dissertation
      fairly and do not overstate its link to the new selection methodology.
- [ ] **(you)** Confirm the dissertation citation [8]: the title-page institution is recorded as City University, London, with the original academic unit; confirm whether the dissertation has a permanent repository URL and whether the target venue treats it as prior dissemination. Its deposit status has **not** been established; the manuscript does not label it "unpublished".
- [ ] **(you)** Decide whether to link the GitHub repository. It identifies
      you, which is fine for arXiv but not for double-blind review.

The manuscript now includes the confirmed independent affiliation, funding and competing-interest declarations, public code and data availability, a provisional factual author-contribution statement and acknowledgement of the original supervisor. Correspondence email and dissertation deposit status remain unspecified; personal scientific sign-off remains outstanding.

## 4. AI-assistance disclosure

- [ ] **(you)** Confirm the concise AI-use statement in the manuscript complies with the selected venue's policy. It identifies assistance with experimental design, implementation, analysis and manuscript preparation without unnecessary promotional emphasis. Do not represent this as proofreading-only assistance.
- [ ] **(you)** Confirm you have read, understood and can defend every
      section. You take responsibility for it. No AI is listed as an author.
- [ ] **(you)** Disclose that the internal review (`REVIEWER_REPORT.md`) and
      the computational rerun (`REPRODUCTION.md`) were also AI-assisted, and
      are not independent human review or reproduction.

## 5. Outstanding publication requirements

- [ ] **(you)** External expert reading by a DP researcher and a
      statistician. Send the PDF with `REVIEWER_REPORT.md` and ask about:
  - Section 3, the privacy scope;
  - Section 4.4, the uncertainty methods;
  - whether the decision endpoint teaches enough beyond known tuning
    effects.
- [ ] **(you)** Ideally, an independent rerun by someone outside this
      workflow, using `REPRODUCTION.md`. Without it, describe the evidence
      as a computational rerun, as the paper does.
- [ ] **(you)** Judge novelty and reader interest. The literature search
      found no study with the same endpoint, which is not proof of absence.
- [x] Jiang et al. (reference 18) venue checked: *2025 IEEE Symposium on Security and Privacy*, pp. 3931–3949 (DBLP conference record and symposium programme). The manuscript citation was updated.
- [ ] Check the accuracy of any new references before posting.
- [ ] Before posting, rebuild in this order:
  1. `python paper/figures/make_manuscript_figures.py`
  2. `python research/configuration_selection/build_review_pdf.py`
  3. `python paper/submission/verify_claims.py --write`
  4. `python -m pytest -m "not slow" -q`
- [ ] Update the header date in `paper/submission/header.tex`.
- [ ] Choose arXiv categories (suggested: cs.LG primary; cs.CR, stat.ML).
      The abstract is within the 1,920-character limit. Do not upload raw
      Census archives.
- [ ] **(you)** Post the preprint yourself, when you are satisfied. Merging
      the PR does not publish anything.
