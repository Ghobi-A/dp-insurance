# ACS decision-audit preprint draft

`review_manuscript.pdf` is a **preprint draft: not peer reviewed and not
submitted**. Author information and declarations are placeholders for the
author to complete (`AUTHOR_CHECKLIST.md`).

| File | Purpose |
|---|---|
| `../proxy_shift_manuscript.md` | Maintained manuscript source; edit this, never the `.tex` |
| `review_manuscript.tex`, `review_manuscript.pdf` | Generated from the Markdown source |
| `../figures/make_manuscript_figures.py` | Draws the manuscript figures from committed artefacts |
| `verify_claims.py` | Recomputes every quantitative claim from committed artefacts; also run by `tests/test_manuscript_claims.py` |
| `CLAIM_EVIDENCE.md` | Generated claim-to-evidence register (`verify_claims.py --write`) |
| `REVIEWER_REPORT.md` | Critical/major/minor review, open issues, venue options |
| `REPRODUCTION.md` | What was independently rerun, with commands and outcomes |
| `AUTHOR_CHECKLIST.md` | What the author must do before posting |
| `RESEARCH_CONTINUITY.md` | Audit against the 2023 MSc dissertation: what was incorporated, excluded and why |

## Build

Pandoc, pdfLaTeX and the usual TeX packages are required:

```bash
python paper/figures/make_manuscript_figures.py
python research/configuration_selection/build_review_pdf.py
python paper/submission/verify_claims.py --write
```

The `tmlr.sty` was retrieved from the official
[JmlrOrg/tmlr-style-file](https://github.com/JmlrOrg/tmlr-style-file/blob/main/tmlr.sty),
blob `c0c62d03c6e2383c688b20965de03800dc15c79c`, on 1 October 2026; only
trailing whitespace is normalized in the local copy. The `preprint` option is a
formatting choice and asserts nothing about review status. Unicode
punctuation is normalized for pdfLaTeX by the build script.

For a double-blind venue, prepare a separate anonymized manuscript and
supplement. This public repository identifies its owner.
