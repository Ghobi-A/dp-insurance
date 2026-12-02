# Computational rerun for the preprint review — 30 November 2026

Every stage reported in the manuscript was rerun from its committed
protocol, into fresh scratch directories, in a different software
environment from the original runs. Nothing was written into `reports/`. The
comparisons below are row by row against the committed artefacts.

**What this is and is not.** This is a *fresh computational rerun* of the
repository's own code, carried out within the same AI-assisted workflow that
produced the study. It shows that the released code and protocols regenerate
the reported results. It is **not** an independent reproduction: no external
researcher has reimplemented the methods, rerun the code or checked the
analysis. That remains an outstanding publication requirement (see
`AUTHOR_CHECKLIST.md`).

## Environment

| | Original runs (pinned) | This rerun |
|---|---|---|
| Python | 3.12 | 3.11.18 |
| torch | 2.14.1+cpu | 2.15.0 (PyPI wheel; the CPU index was not reachable) |
| Opacus | 1.6.0 | 1.6.0 |
| numpy / pandas | 2.3.5 / 2.2.3 | 2.4.6 / 3.1.1 |
| scipy / scikit-learn | 1.17.0 / 1.8.0 | 1.17.1 / 1.9.1 |
| Census archives | checksums recorded in each manifest | downloaded fresh from www2.census.gov; all 25 (2018) and 5 (2017) SHA-256 checksums match |

## Results

| Stage | Command (output to a fresh directory) | Outcome |
|---|---|---|
| Synthetic development, 160 fits | `python -m dp.publication_study --config research/proxy_shift/clipping_development.json --output-dir <new>` | metrics and decisions **bit-identical** |
| Synthetic confirmation, 120 fits | `python -m dp.publication_study --config research/proxy_shift/confirmation.json --output-dir <new>` then `python -m dp.publication_diagnostics --confirmation-dir <new>` | metrics and decisions **bit-identical**; primary result equal to about 1e-17 (summation order) |
| Marginal interval calibration | `python -m dp.publication_diagnostics --calibration-output <new>.json` | **identical** |
| ACS 2018 pilot, 40 fits | `python -m dp.publication_study --config research/proxy_shift/acs_external.json --cache-dir <cache> --output-dir <new>` | metrics and decisions **bit-identical** |
| ACS bootstrap diagnostic | `python -m dp.publication_diagnostics --acs-bootstrap-config research/proxy_shift/acs_external.json --bootstrap-output <new>.json` | **identical** |
| Complete-family calibrations | `python -m dp.selection_calibration --output <new>.json`; `python -m dp.calibration_followup --config research/configuration_selection/calibration_followup.json --output <new>.json` | **identical** (excluding stored code hashes) |
| ACS 2017 replication, hashed, 420 fits | `python -m dp.configuration_selection --config research/configuration_selection/acs_replication.json --output-dir <new> --cache-dir <cache>` | every selection, abstention and success flag **identical**; `primary_result.json` identical; numeric fields within 1.4e-6 |
| ACS 2017 replication, digits, 420 fits | same with `acs_digits.json` | every selection, abstention and success flag **identical**; `primary_result.json` identical; numeric fields within 2.3e-6 |
| AUTO-S supplement, hashed, 200 fits | `python -m dp.clipping_comparator --config research/configuration_selection/clipping_hashed.json --output-dir <new> --cache-dir <cache>` | every decision **identical**; numeric fields within 1.3e-6 |
| AUTO-S supplement, digits, 200 fits | same with `clipping_digits.json` | every decision **identical**; numeric fields within 1.2e-6 |
| Committed summaries from saved runs | `summarize_results.py`, `summarize_followup.py` in a scratch copy | CSV, JSON and Markdown **byte-identical**; SVG/PNG differ only through matplotlib 3.11 vs 3.10 |
| Saved-artefact validation | `python -m dp.artifact_validation` | all four runs consistent |
| Manuscript numbers | `python paper/submission/verify_claims.py` | 80/80 claims match committed artefacts |
| Manuscript numbers from the *rerun* outputs | `verify_claims.py` against a copy in which the rerun outputs replace the committed artefacts | **80/80 claims unchanged** at the printed precision (28 committed artefacts replaced by their rerun counterparts) |

**Where the 2017 numbers differ, and why.** The three-recipe 2017 runs use
`torch.use_deterministic_algorithms(True)`. Under torch 2.15 a small fraction
of predictions change in the last floating-point bit. That can reorder one
tied pair of scores, which moves an AUC by about 5e-7, the size of one pair
among roughly a million. No selection, abstention or external success
changed. The synthetic and 2018 stages reproduced bit for bit.

**Effect on conclusions: none.** Every figure the manuscript prints is the
same when recomputed from the rerun outputs, which is the strongest check
available here. Differing rows by stage, out of all rows:

| Stage | metrics rows differing | decision rows differing | case rows differing |
|---|---:|---:|---:|
| Replication, hashed | 173/1920 | 118/2560 | 88/1280 |
| Replication, digits | 145/1920 | 180/2560 | 57/1280 |
| Supplement, hashed | 69/1080 | 95/2400 | 23/1200 |
| Supplement, digits | 47/1080 | 2/2400 | 2/1200 |

A "differing" decision or case row differs only in a numeric column (a
recorded gap or worst-case AUC); every categorical column is identical,
including the selected candidate, abstention, failure and success.

## Not reproduced

* **Issue #56's exact rerun conditions.** That gate asks for "the historical
  launch sources and recorded runtime versions". This rerun differs on both:
  * the 2017 replication runs (hashed and digits) used `src/dp/proxy_shift.py`
    as later modified in `9fe7889`. That commit only added the AUTO-S branch;
    the standard-clipping path is unchanged (`git diff 3871f7c 9fe7889 --
    src/dp/proxy_shift.py`). The supplement runs used their exact launch
    sources.
  * the runtime was torch 2.15.0 (PyPI) and Python 3.11, not the pinned
    2.14.1+cpu and Python 3.12.

  Whether this satisfies the gate is the author's decision. The literal
  alternative is to rerun from a checkout of `3871f7c` under the pinned
  runtime (about 1–2 CPU hours on 4 cores).

* The original CPU-index torch build (`2.14.1+cpu`) and Python 3.12. The
  rerun used a different environment, so agreement here is cross-environment
  evidence, not a bitwise guarantee.
* The LiRA studies and the insurance benchmark: outside this manuscript.
* An independent re-implementation of the methods. The rerun executes the
  repository's own code.
