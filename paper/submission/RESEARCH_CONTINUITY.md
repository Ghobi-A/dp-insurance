# Research-continuity audit: 2023 MSc dissertation → current manuscript

**Source.** G. Aravindan (2023), *Balancing Privacy To Utility: A Survey of
Differential Privacy and Noise Mechanisms in Health Insurance Data*, MSc
dissertation in Data Science, School of Science and Technology, City
University, London (99 pages). It is cited as manuscript reference [8], as
an MSc dissertation with repository/deposit status not yet established.

**Availability.** The dissertation is not distributed with this repository
and is not in a public repository. It is cited only as research background,
so reviewers can see that this paper continues it; the page references below
let the continuity claims be checked against it if it is requested from the
author.

**Rule applied.** Material from the dissertation enters the manuscript only
where it serves a scientific purpose: research provenance, or a primary
reference that the manuscript needed anyway. No dissertation result,
definition, figure or dataset is reused. The added continuity text is one
paragraph of 154 words (Introduction, "Relationship to earlier work").

Page numbers below are the dissertation's printed page numbers, with PDF
pages in parentheses.

## Objectives in the dissertation, and whether the manuscript addresses them

| Dissertation statement (verified in the text) | Where | Addressed by the current manuscript? |
|---|---|---|
| The original plan was "ambitious, aiming to delve into sophisticated techniques like … (DP-SGD) …, along with examining the extensions of differential privacy, such as Rényi differential privacy" | §6.8.0.1, p. 77 (PDF 89) | **Yes.** DP-SGD with Opacus RDP accounting is the training method throughout (manuscript §3–4). |
| DP-SGD with TensorFlow-Privacy hit "technical issues and compatibility problems"; Rényi DP "encountered roadblocks" | §6.8.0.2, p. 78 (PDF 90) | **Yes**, as context only: the manuscript implements both, but does not discuss the earlier failures. |
| The project "initially aimed to … develop a method to quantise this tradeoff" (privacy–utility) | §6.8.0.2, p. 78 (PDF 90) | **Partly.** The manuscript measures utility loss at fixed accounted budgets and splits it into clipping and noise components. It does not propose a general method for quantifying the trade-off. |
| Future work: "The exploration of Renyi Differential Privacy (RDP) … The crucial task is to quantify and fine-tune the privacy parameters to optimise utility" | §6.9, p. 81 (PDF 93) | **Partly.** The audited rule chooses a privacy budget against a utility target under RDP accounting. The manuscript evaluates how reliable that choice is; it does not optimise privacy parameters. |
| Custom noise functions were applied to data before training, by design | §6.8.0.2, p. 79 (PDF 91) | **Replaced.** The manuscript uses accounted DP-SGD instead. The continuity paragraph notes that the earlier experiments had no formal accounting. |
| Membership-inference experiments were removed after implausible results | §6.8.0.2, p. 79 (PDF 91) | **Not addressed here.** Membership inference is out of this manuscript's scope; the repository studies it separately. |
| Dynamic privacy budgets, federated learning, scalability, policy frameworks | §6.9, p. 81 (PDF 93) | **No.** Out of scope. |

**What the dissertation did not anticipate.** It contains no distribution
shift or held-out environments. It has no uncertainty-aware or
validation-constrained budget selection and no clipping. Its only selection
procedure is grid-search tuning of an SVM (§6.3, PDF 57). The manuscript
therefore says explicitly that its question, the uncertainty-aware rules and
the held-out-state design "are new here and were not proposed in the
dissertation".

## Source-to-manuscript mapping

| Dissertation material | Decision | Where / why |
|---|---|---|
| Privacy–utility trade-off motivation (Ch. 1; §6.9) | **Incorporated, condensed** | One sentence in the continuity paragraph. The Introduction's own motivation (choosing ε by a utility target) is specific to this paper. |
| Original objectives (§6.8.0.1) and technical constraints (§6.8.0.2) | **Incorporated** | Continuity paragraph: DP-SGD and Rényi DP planned but not completed; RDP parameter tuning named as future work. Paraphrased, not quoted. |
| Limitations of the perturbation experiments (§6.8.0.2) | **Incorporated as motivation** | Continuity paragraph: no formal privacy accounting; membership-inference experiments withdrawn. Used to distinguish the earlier exploratory work from the accounted methodology here. |
| Blanco-Justicia et al. (2022/2023), cited in §2.1, p. 9 (PDF 21) | **Incorporated, re-verified** | Related work, manuscript reference [19]. Checked against the full text (arXiv 2206.04621v2; ACM Computing Surveys 55(8), DOI 10.1145/3547139). The paper argues DP-ML practice is "utility-first" (Sections 1, 5 and 6). Relevant because the audited rule is a utility-first budget choice. The paper does not discuss distribution shift or uncertainty in utility estimates, and the manuscript does not attribute that to it. |
| Dwork et al. (TCC 2006) and Dwork et al. (EUROCRYPT 2006), dissertation refs [16], [17] | **Incorporated, re-verified** | Manuscript references [1], [2] for the definitions of ε-DP and (ε, δ)-DP, which the manuscript previously left uncited. Verified as LNCS 3876, pp. 265–284 and LNCS 4004, pp. 486–503. |
| Mathematical foundations of DP (Ch. 3–4) | **Excluded** | The manuscript needs no tutorial and cites primary sources instead. Several dissertation definitions are not reusable (next rows). |
| Interpretation of δ as "Probability of Data Leakage" / "probability of a privacy breach" (PDF 26–27) | **Excluded: incorrect** | δ bounds the failure of the ε-guarantee in a distributional sense; it is not the probability that a breach occurs. |
| "Exponential noise" presented as a component of the exponential mechanism (§4.0.2, PDF 31–32) | **Excluded: incorrect** | Adding exponential-distribution noise is not the exponential mechanism. |
| One-sided geometric noise (§4.0.4) | **Excluded** | Not in general the standard (two-sided) geometric mechanism; no DP guarantee was established. |
| Custom input-perturbation results across ε (Ch. 6) | **Excluded** | No formal accounting, so ε values are not comparable with accounted DP-SGD budgets. Different dataset (insurance) and models. A "historical comparison" would not be methodologically meaningful. |
| Membership-inference accuracy results (§6.8.0.2) | **Excluded** | Withdrawn in the dissertation itself. Attack accuracy alone does not establish a privacy guarantee. |
| Healthcare privacy case studies (§2.1.1, data breaches) | **Excluded** | Motivates privacy generally, not this utility-decision audit on ACS income data. |
| Other surveys cited in §2.1 (Dyda et al.; Nettleton et al.; healthcare/federated surveys) | **Excluded** | Not about DP-SGD configuration or budget selection. Nettleton et al. concerns noisy labels/attributes, not DP. |
| Dwork & Roth (2014), dissertation ref [13] | **Excluded** | Not needed alongside the primary definitions. The dissertation entry also names the wrong venue ("Theoretical Computer Science"; the correct venue is *Foundations and Trends in Theoretical Computer Science* 9(3–4)). |
| SVM, decision-tree and neural-network theory (Ch. 5) | **Excluded** | Not used by this paper. |
| Noise distribution plots and result figures | **Excluded** | Not evidence for this paper. |
| Ethics discussion of the insurance data (§6.7) | **Excluded** | The insurance data are not used in this paper. |

## Points for the author to confirm

1. **Institution name.** The original 2023 title pages name Ghobikan Aravindan,
   the Division of Data Science, and City University, London. The school name
   contains a duplicated "and"; the bibliographic entry normalises that typo.
   The institution is now City St George's, University of London (2024 merger),
   but the thesis citation retains its historical institution. Any current
   affiliation needs separate author confirmation.
2. **Deposit status.** Confirm whether the dissertation is in a university
   repository. If it is, cite its repository URL; the current manuscript does
   not assert that it was unpublished. Check how the target venue treats prior
   dissemination.
3. **Your own reading.** Confirm that the continuity paragraph describes your
   2023 work fairly. It describes your work, so you are the authority on it.
4. **Original supervisor and author.** The 2023 dissertation's signed
   declaration names Ghobikan Aravindan, and its acknowledgement thanks
   Nikos Komninos for supervision. The supervisor is not automatically a
   co-author of the present study.
5. **Date of Blanco-Justicia et al.** The dissertation cites it as 2022 (the
   online date). The ACM issue is dated 2023, so the manuscript gives "2023;
   online 2022".
