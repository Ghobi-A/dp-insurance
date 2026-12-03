# Configuration and Uncertainty Sensitivity of DP-SGD Utility Recommendations Under Geographic Shift: A Reproducible ACS Decision Audit

**Preprint draft, revised 30 November 2026. Not peer reviewed and not submitted.**
Author: **Ghobikan Aravindan** — Independent Researcher, London, United Kingdom.

## Abstract

Practitioners who train with DP-SGD often pick a privacy budget by asking
which candidate still meets a utility target on validation data. We audit how
reliable such recommendations are, in a public-data benchmark on ACSIncome.
Validation-only rules choose the smallest per-candidate ε whose model stays
within 0.03 AUC of a non-private reference and above an AUC floor of 0.70. A
choice is successful only if both held-out states also meet both constraints.

In a protocol fixed before external scoring (ACS 2017; California source,
Oregon/Washington validation, Colorado/Utah test; 20 seeds; 840 model fits
across two feature representations), the frozen primary rule searched one
fixed recipe at clipping norm 1 with uncertainty bounds. It produced
successful recommendations in 0/20 and 1/20 seed cases. Joint search over
clipping norm and recipe succeeded in 20/20 under every validation rule, and
shift-aware validation added no yield. At this tolerance almost every
recommendation made also passed externally, so yield differences come from
abstention. A post hoc re-analysis shows both conclusions depend on the 0.03
tolerance.

A 400-fit supplement shows that one fixed recipe at clipping norm 5 already
achieves 19/20 or 20/20 under the asymptotic bounds. There, shift-aware
validation gained one case in one representation, with an interval including
zero. AUTO-S clipping under the same schedule produced no bounded
recommendation. The household-cluster sandwich bounds undercovered in a
rare-label simulation (173/199 = 0.869 against nominal 0.95). A conservative
concentration bound covered every simulation but abstained on every ACS case.

These are negative and replication-type findings: availability depends on
clipping configuration and the uncertainty rule. Each ε is a per-candidate
training guarantee; the recommendation procedure is not differentially
private.

## 1. Introduction

Differential privacy (DP) [1,2] limits how much any one record can change
the distribution of an analysis's output. Differentially private stochastic
gradient descent (DP-SGD) [3] applies this to model training. Its formal privacy
budget is computed by an accountant such as Rényi DP [4]; we use the Opacus
implementation [5]. In applied work the budget is rarely given in advance.
A natural practice is to train a few candidates and choose the strongest
privacy level that still meets a utility requirement on validation data.
That decision has three properties that are easy to overlook.

1. It depends on training configuration as well as noise. The clipping norm
   and learning rate interact strongly in DP-SGD [6,7], so "the privacy cost"
   measured at one configuration can be mostly a clipping cost.
2. It depends on how validation uncertainty is handled. A point estimate can
   recommend a candidate that later fails; a confidence bound can abstain.
3. It may be applied where the data distribution differs from validation.

We ask a narrow empirical question:

> When a validation-only rule recommends a DP-SGD candidate subject to a
> relative utility-loss margin and an absolute AUC floor, how often does the
> recommendation exist and survive held-out geographic shift, and how much do
> the answers depend on clipping configuration, feature representation,
> shift-aware validation and the uncertainty rule?

Our contribution is a **reproducible decision audit**, not a new mechanism,
optimizer or inference method:

* a frozen-before-scoring protocol whose primary endpoint is *successful
  recommendation yield*, reported together with coverage, abstention and
  selected-case failure;
* matched ordinary, clipping-only and DP-SGD controls that split each utility
  gap exactly into optimization, clipping and added-noise components;
* evidence that, on the examined ACS splits, recommendation availability is
  governed by clipping configuration and the uncertainty rule, while
  validating on shifted states adds no reliable successful yield;
* a calibration check showing that a standard asymptotic cluster bound
  undercovers in a rare-label scenario, and that a conservative alternative
  abstains everywhere on ACS.

Most ingredients are established, as Section 2 explains. A reader should take
away measured decision consequences on one public tabular task, with all
artefacts released for checking, rather than a general rule. The study uses
census income data, not insurance data, and draws no conclusion about
insurance pricing, underwriting or claims.

**Relationship to earlier work.** This study continues the author's MSc
dissertation on privacy–utility trade-offs in health insurance data [8].
That work compared custom input-perturbation noise across several supervised
learners. Its original plan included DP-SGD and Rényi DP, but these were not
completed because of implementation difficulties. It named tuning privacy
parameters under Rényi DP to optimise utility as future work. Its
perturbation experiments did not include formal privacy accounting, and its
membership-inference experiments were withdrawn. The present paper takes up
the unfinished objectives with accounted DP-SGD, RDP accounting [4] and
protocols frozen before scoring. It also asks a different question. The
dissertation compared predictive performance under added noise; this paper
audits whether a utility-constrained choice of privacy budget survives
distribution shift. That question, the uncertainty-aware decision rules and
the held-out-state design are new here and were not proposed in the
dissertation. No dissertation result, definition or dataset is reused; the
insurance data do not appear in this paper.

## 2. Related work and scope of the contribution

**Hyperparameters and clipping in DP-SGD.** Clipping norm, learning rate and
batch size are tightly coupled in DP-SGD [6,7]. Practical guidance on DP
training covers hyperparameter tuning and the reporting of privacy
guarantees [9]. Automatic clipping such as AUTO-S [10] was proposed
partly to remove the clipping-threshold choice. Simple models on good
features are often strong private baselines [11]. Our finding that availability
depends on clipping is therefore an instance of known behaviour, measured
through a decision endpoint.

**Privacy of hyperparameter and budget selection.** Selecting among private
candidates is itself a release that needs accounting [12,13,14]. Panda et al.
[15] give accounted adaptive search and evaluate distribution shift.
Mohapatra et al. [7] study "honest" tuning, in which the tuning process
counts against the privacy budget.
Accuracy First [16], Brownian Noise Reduction [17] and related work [18]
choose privacy levels subject to accuracy requirements with formal
guarantees. Blanco-Justicia et al. [19] argue that DP practice in ML is often
"utility-first": parameters are tried until accuracy is acceptable, and the
resulting loose budgets weaken the ex ante meaning of the guarantee. The rule
we audit is a utility-first choice of this kind; we measure how reliable it
is and do not endorse the ε it selects. Our benchmark implements none of these mechanisms. It uses public
data and a non-private reference model, and it measures decision reliability
only (Section 3).

**Model selection under shift.** Held-out-domain model selection is central
in domain generalization [20]. The ACS/Folktables tasks were introduced
partly for geographic and temporal shift evaluation [21]. Connections between
out-of-distribution generalization and privacy [22,23], and unequal accuracy
costs of DP [24], are also established. Broad utility comparisons of DP
placements exist [25]. The same formal ε can yield different empirical
privacy outcomes [26]. We study external *utility* of a recommendation,
not memorization.

**What is new here, and what is not.** We found no prior study with the same
endpoint: successful recommendation yield under a common-reference gap and an
absolute floor, with explicit abstention, matched clipping/noise controls and
held-out states. This is search non-detection, not evidence that no such
study exists. The individual ingredients are standard. The study should be
read as an empirical audit and negative-result replication.

## 3. Privacy scope

The privacy statements in this paper are deliberately narrow.

**What each ε covers.** Each DP-SGD candidate is trained with Poisson
sampling, per-example clipping and Gaussian noise. The clipped noisy sum is
normalized by the fixed expected batch size. The Opacus RDP accountant [4,5]
reports achieved (ε, δ = 10⁻⁵) under add/remove adjacency. The protected unit is one
person-row of the fixed 3,000-row training cohort. The feature map uses fixed
public numeric bounds, category domains and hashing or digit codes, and the
label threshold (income > $50,000) is fixed. So the prepared record is a
fixed function of the raw person record, and prepared-record and raw-record
adjacency coincide *within that cohort*.

**What it does not cover.**

* *Cohort construction.* The cohort is drawn from a state archive by
  permuting households and truncating to exactly 3,000 rows. Adding or
  removing one person in the archive can change which rows are drawn. The
  guarantee therefore conditions on the realized cohort; it is not a
  guarantee about the archive or the sampling step, and no amplification by
  subsampling is claimed.
* *Households.* Household members are distinct records. Household-disjoint
  partitions and household-clustered inference do not give household-level
  DP.
* *Selection.* The decision rule compares each candidate with a *non-private*
  ordinary model trained on the same records, and with the other candidates,
  using validation AUC. If the training data were private, the recommendation
  (which candidate, and therefore which ε) would itself be an unaccounted
  release [7,12,13]. Neither the chosen model nor the decision carries the
  candidate's ε as an end-to-end guarantee.
* *The research release.* Hundreds of fits per study, ordinary and
  clipping-only controls, metrics, logs and predictions are released without
  accounting. Noise uses a seeded, non-cryptographic generator so that the
  study is reproducible.

All data are public. The study evaluates how reliable a decision procedure is,
not a private deployment, and it does not endorse any ε as acceptable.

## 4. Methods

### 4.1 Models, training and controls

Within a seed, every fit of a recipe shares the same initialization and
Poisson batch stream, and private fits share a seeded noise stream. Each
recipe is trained ordinarily, with per-example clipping and zero noise, and
with DP-SGD at requested ε = 2 or 8. Candidates within a seed are therefore
matched, not independent, draws. All use plain SGD and the same
expected-batch normalization. The base recipe is a one-hidden-layer
tanh MLP with 16 units, 50 epochs and learning rate 0.1. The 2017 replication
adds a 32-unit MLP (100 epochs, learning rate 0.05) and logistic regression
(100 epochs, learning rate 0.1). Training uses 3,000 rows and an expected
batch of 3,000/12 = 250 (sampling rate 1/12). The noise multiplier is solved
for each requested ε at the run's step count. Achieved ε lies between 1.9910
and 1.9948 for requested ε = 2, and between 7.9957 and 7.9982 for requested
ε = 8. These values use the RDP-to-(ε, δ) conversion of Balle et al. [27], as
implemented in Opacus. The classic conversion [4] would report about 2.34 and
8.8 for the same mechanisms, so reported ε depends on the conversion. We use
δ = 10⁻⁵, below $1/n \approx 3.3 \times 10^{-4}$ for the 3,000-row training
cohort.

Let R be the common reference model (Section 4.3), and let ord, C and D be
the ordinary, clipping-only and DP models of one recipe and seed. The AUC gap
then splits exactly:
$A_R - A_D = (A_R - A_{\mathrm{ord}}) + (A_{\mathrm{ord}} - A_C) + (A_C - A_D)$.
The three terms are the optimization (reference-choice), clipping and
added-noise components. They are matched descriptive differences, not causal
effects; components can be negative. Raising the clipping norm also raises
the absolute noise scale at a fixed noise multiplier, so a norm contrast
measures a configuration effect, not an isolated clipping effect.

### 4.2 Data and environments

**ACSIncome.** We use the official ACS one-year person files for 2018
(pilot) and 2017 (replication) [28,29], with ACSIncome eligibility (age > 16,
income > 100, hours > 0, weight ≥ 1) and target income > $50,000 [21].
Classification is unweighted; it is not survey-weighted population
inference. Numeric features use fixed public bounds and categories use fixed
domains. Occupation and birthplace use modulo hashing (primary) or a public
decimal-digit one-hot code (prespecified sensitivity); neither is the
standard Folktables encoding. Source partitions are formed from whole
households; the last household drawn can be truncated, and its remaining
rows are discarded. Each seed redraws cohorts from the same archives, so
seeds are training and cohort replicates, not independent populations.

**Synthetic development.** A controlled generator with a proxy feature
(`src/dp/proxy_shift.py`) gives independent train, validation and test
streams per seed. Validation retains the proxy at rates 0.5/0.75, test at
0/0.25. Proxy removal is controlled by construction.

### 4.3 Decision rule and outcome

For candidate k and validation environment e, let $\Delta_{k,e} = A_{R,e} - A_{k,e}$
be the gap to the common reference R and $A_{k,e}$ the candidate AUC. With
tolerance $\tau = 0.03$, floor f = 0.70 and safety margin m, the rule accepts k if
$\varepsilon_k$ does not exceed the privacy cap of 8 and, in every specified
validation environment,
$U(\Delta_{k,e}) \le \tau - m$ and $L(A_{k,e}) \ge f + m$. Here U and L are either
the point estimates or the bounds of Section 4.4. Among accepted candidates
the rule chooses the smallest achieved ε, then the best worst-environment
lower AUC, then a fixed identifier. If no candidate is accepted it abstains.
The reference R is the ordinary model with the highest source-validation AUC.

Validation rules use the source state alone ("source-only"), add the shifted
validation states ("shift-aware"), or add occupation-masking stress tests
("proxy stress"). Search policies differ in the candidates they may choose
from: a fixed recipe and norm with ε only; a fixed recipe with joint norm and
ε; or joint recipe, norm and ε.

Choices are written to disk before any external test record is loaded. A
case (seed × representation) is **successful** if a candidate is selected
*and* it meets both constraints in both test states. Abstention is zero
yield, not failure. The two test states share one model, so they are not
independent trials.

### 4.4 Uncertainty for validation AUC

AUC and paired AUC differences use DeLong placement values [30]. Influences
are summed within households, and a cluster sandwich variance is formed
[31]. One-sided t bounds with (clusters − 1) degrees of freedom are
Bonferroni-adjusted over a family that is **common to every policy**:
2 endpoints × 12 candidates × 5 validation environments × 3 possible
references = 360. The family covers all environments and references even for
policies that use fewer, which makes restricted policies more conservative
than they would be under their own family. At least 20 records per class and
30 clusters are required; boundary AUCs are treated as unsupported. These are
asymptotic, model-conditional bounds for the sampled validation cohorts.
They are not finite-sample or unseen-state guarantees.

A conservative sensitivity uses the bounded-differences inequality [32],
conditioning on labels and household membership. With P positives, N
negatives and household counts $p_h, n_h$, replacing household h's scores
moves AUC by at most $c_h = p_h/P + n_h/N - p_h n_h/(PN)$. With
$r = \sqrt{\tfrac12 \sum_h c_h^2 \log(M/\alpha)}$ and within-household pair mass
$w = \sum_h p_h n_h/(PN)$, the bounds are $\hat A - r - w$ for AUC and
$\hat\Delta + 2r + 2w$ for the gap. The w term bounds the bias of
within-household pairs. Three assumptions are needed: independent
score-generating households, fixed models, and a common class-conditional
score law across households given the label vector. They hold in our
simulations but need not hold in ACS, so on ACS this is a sensitivity
analysis, not a certificate.

### 4.5 Study stages and inference

| Stage | Data | Seeds | Fits | Status |
|---|---|---:|---:|---|
| Synthetic development | generator, 2 strengths × 4 norms | 10–14 | 160 | exploratory |
| ACS pilot | 2018; source CA, validation OR/WA, test NV/AZ | 10–14 | 40 | exploratory |
| Synthetic confirmation | generator, norms 1/5, ε = 2 | 100–119 | 120 | prospective, one primary contrast |
| ACS replication | 2017; source CA, validation OR/WA, test CO/UT; 2 representations | 200–219 | 840 | prospective, one primary endpoint |
| AUTO-S supplement | same 2017 split, 2 representations | 300–319 | 400 | supplementary, after replication outcomes were known |
| Calibration | Gaussian clustered simulations | fixed | — | diagnostic |

: Study stages. Seeds are listed as ranges.

Fit counts include ordinary and clipping-only controls. Seeds, not fits or
environment evaluations, are the replication units.

*Synthetic confirmation.* After development, one primary contrast was fixed:
the norm-1 minus norm-5 change in total gap under complete proxy removal, at
ε = 2 and strength 0.90. The test is a paired t-test over 20 fresh seeds,
with a 0.01 AUC practical margin. The development paired SD of 0.0088 implied
that about 7 seeds would give 80% power; at least 20 were required.

*ACS replication.* The primary endpoint was bounded joint-recipe shift-aware
minus bounded fixed-recipe (norm 1) source-only successful yield, at margin
0. Other contrasts are descriptive. The frozen paired t summary degenerates
when all paired differences are equal. A supplementary conservative interval
is therefore reported: the Bonferroni-combined difference of Clopper–Pearson
[33] intervals for the two discordance probabilities. It was added during
execution, before the decisions were inspected, and is labelled as
supplementary.

*Provenance.* Public protocol commits precede the public result commits for
the replication (`3871f7c`) and the supplement (`9fe7889`). Launch source
hashes match the completed runs. The synthetic confirmation protocol appears
publicly only together with its results (`e2078e0`); its prospective order
rests on a local record. None of these is an independently timestamped
preregistration.

## 5. Results

### 5.1 Synthetic development and confirmation

In development at ε = 2, complete proxy removal widened the gap by 0.02994
AUC at norm 0.5. Of this, 0.02964 was clipping and 0.00030 added noise (means
over both strengths). At norm 1 the interaction was 0.00093, and at norm 5 it
was −0.00027. A clipping-dominated shift interaction at one low norm therefore did
not persist at larger norms. Source-only selection failed in 12/20 held-out
evaluations at norm 0.5 and 5/20 at norms 1, 2 and 5. At norm 0.5,
proxy-stress validation abstained in 3 of 10 cases and failed 6 of the
remaining 14 evaluations. At norms 1, 2 and 5 it made the same choices as
source-only selection. Point and bounded rules made identical choices.

In the prospective confirmation, the norm-1 minus norm-5 interaction was
**0.008275 AUC** (95% CI **[0.004092, 0.012458]**, p = 0.000556, 18/20 seeds
positive). The contrast is distinguishable from zero for this generator and
recipe. Its interval contains the 0.01 margin, so it shows neither an effect
above the margin nor equivalence below it. Every validation rule made the
same choice in every seed; held-out failures were 20/40 at norm 1 and 19/40
at norm 5.

### 5.2 ACS 2018 pilot

At ε = 2, mean source-test AUC was 0.85578 for the reference. It was 0.82488
for the private model at norm 1 and 0.84627 at norm 5. Mean
per-example clipping rates in the clipping-only controls were 54.9% at norm 1
and 1.69% at norm 5. Under norm 1, bounded selection abstained on all five
seeds under every rule; point source-only selection chose three seeds and
failed one of six external evaluations. Under norm 5, every rule chose all
five seeds and all ten external evaluations passed. At norm 5 and ε = 2, mean
private AUC was 0.82875 in AZ and 0.81291 in NV, against reference means
0.84276 and 0.82428. The pilot motivated the replication; it is not a
failure-rate estimate.

For one predetermined source-validation cell (seed 10, norm 1, ε = 2), the
influence-based gap upper bound was 0.03419 and a 999-replicate paired
household bootstrap gave 0.03436. Both marginal bounds exceed the 0.03
tolerance, so the two methods agree in this cell.

### 5.3 ACS 2017 replication

Table 2 gives outcomes at safety margin 0. Under uncertainty bounds, the frozen
fixed-recipe baseline (base MLP, norm 1) selected in 0/20 hashed and 1/20
digit cases. Every joint policy selected and succeeded in all 20 cases under
both representations, whether validating on the source alone, on the shifted
states or on proxy stress. The primary contrast is +1.00 (hashed) and +0.95
(digits). The supplementary conservative intervals are [0.6065, 1.0000] and
[0.5239, 0.9994]. The frozen t summary degenerates for the hashed
contrast (all differences equal) and is not used.

| Representation | Policy | Point: selected / successful | Bounds: selected / successful |
|---|---|---:|---:|
| Hashed | Fixed recipe, ε only, source (primary baseline) | 10 / 10 | 0 / 0 |
| Hashed | Joint norm, source | 20 / 20 | 20 / 20 |
| Hashed | Joint recipe, source | 20 / 20 | 20 / 20 |
| Hashed | Joint recipe, shift-aware (primary) | 20 / 20 | 20 / 20 |
| Hashed | Logistic only, shift-aware | 20 / 20 | 20 / 20 |
| Digits | Fixed recipe, ε only, source (primary baseline) | 19 / 17 | 1 / 1 |
| Digits | Joint norm, source | 20 / 20 | 20 / 20 |
| Digits | Joint recipe, source | 20 / 20 | 20 / 20 |
| Digits | Joint recipe, shift-aware (primary) | 20 / 20 | 20 / 20 |
| Digits | Logistic only, shift-aware | 20 / 19 | 20 / 20 |

: ACS 2017 replication, 20 seed cases per row, safety margin 0. A
case is successful if the selected candidate meets both constraints in both
CO and UT.

Three features of Table 2 drive the interpretation.

1. **Source-only joint search matches shift-aware search.** Validating on
   OR/WA added no successful yield.
2. **Selected recommendations almost never failed.** Across all policies and
   all four safety margins, every one of the 915 selected bounded policy
   outcomes passed both test states. These outcomes are strongly correlated,
   not independent observations: they come from the same 40 seed cases and
   often select the same model. Per-policy counts are in Table 2. Under point estimates at margin 0, 4 of 154 selected digit
   cases failed (fixed recipe source-only 2, fixed recipe shift-aware 1,
   logistic 1) and none of 136 hashed cases did. Yield differences therefore
   come from abstention, not from failed transport.
3. **The baseline is a known-sensitive configuration penalized by a common
   family.** At norm 1 the base MLP's mean source clipping gap at ε = 2 was
   0.02884, almost the whole 0.03 tolerance. At norm 5 it was 0.00010, while
   the added-noise gap rose from 0.00136 to 0.01153 (hashed). The point
   baseline still succeeded in 10/20 and 17/20 cases. Under bounds it is also
   charged the 360-endpoint family of the full search.

Source-only joint search chose ε = 2 in all 20 cases under both
representations. Shift-aware joint search chose the weaker ε = 8 in 3
(hashed) and 4 (digits) of 20 cases, with no gain in yield. Under bounds the
selected recipe was almost always the base MLP at norm 5 (18/20 hashed, 19/20
digits for joint source-only search).

With margin 0.01 the joint source-only and shift-aware policies still
succeeded in 20/20 under both representations. All margins (0, 0.005, 0.01,
0.02) are reported in the released artefacts; none was chosen using test
outcomes.

**Post hoc sensitivity to the constraints.** The tolerance and floor were
frozen before scoring. After the results were known, we re-applied the same
selection rule to the saved validation metrics for τ ∈ {0.02, 0.03, 0.05}
and f ∈ {0.65, 0.70, 0.75}, and scored the choices on the saved test metrics.
Nothing was retrained. At the frozen values the re-analysis reproduces
Table 2 exactly. The floor never binds: no outcome in Table 3 changes
across f, and every model selected by bounded joint search cleared it by at
least 0.1031 AUC in both test states. The tolerance matters (Table 3).

| Representation | Policy | τ = 0.02 | τ = 0.03 (frozen) | τ = 0.05 |
|---|---|---:|---:|---:|
| Hashed | Fixed recipe, ε only, source | 0 / 1 | 0 / 10 | 13 / 20 |
| Hashed | Joint recipe, source | 18 / 12 | 20 / 20 | 20 / 20 |
| Hashed | Joint recipe, shift-aware | 20 / 15 | 20 / 20 | 20 / 20 |
| Digits | Fixed recipe, ε only, source | 0 / 2 | 1 / 17 | 20 / 20 |
| Digits | Joint recipe, source | 20 / 14 | 20 / 20 | 20 / 20 |
| Digits | Joint recipe, shift-aware | 20 / 15 | 20 / 20 | 20 / 20 |

: Post hoc successful yield out of 20 by gap tolerance τ (floor 0.70),
bounds / point estimates.

Two conclusions depend on the frozen tolerance. First, at τ = 0.05 the fixed
baseline recovers, so the primary contrast largely reflects how close the
norm-1 clipping gap (0.02884) sits to τ = 0.03. Second, at τ = 0.02 selected
recommendations do fail externally. Source-only joint search had 8 (hashed)
and 6 (digits) selected failures out of 20 under point estimates, and 2
(hashed) under bounds. Shift-aware joint search never did worse. Under point
estimates its paired gains were +0.15 [−0.1721, 0.4110] (hashed) and +0.05
[−0.1961, 0.2793] (digits), while still choosing ε = 2 in 19 and 20 of 20
cases. Under bounds the hashed gain was +0.10 [−0.1882, 0.3486], but there
it chose the weaker ε = 8 in 18 of 20 cases. Every interval includes zero.
These are exploratory observations, not tested hypotheses.

At the frozen constraints, the external margin of selected models was thin on
the gap and wide on the floor. Under bounds, the smallest remaining gap slack
in joint search was 0.0027–0.0046 AUC (median 0.0120–0.0159).

### 5.4 Supplement: published automatic clipping and fixed norms

This supplement was designed after the replication outcomes were known and
reuses the 2017 split with new seeds 300–319. It is supplementary evidence,
not independent confirmation. Each seed adds ten matched fits: one ordinary
reference, three noise-free transformed controls, and DP candidates at
norms 1 and 5 and under AUTO-S [10]. AUTO-S normalizes each per-example
gradient as $g_i/(\lVert g_i \rVert_2 + 0.01)$, with unit sensitivity and the same noise
and accounting. All share the base recipe, which is not retuned for AUTO-S.
The Bonferroni family here is 36 for every rule, so absolute yields are not
comparable with Section 5.3.

| Representation | Policy | Point: selected / successful | Sandwich: selected / successful |
|---|---|---:|---:|
| Hashed | Fixed norm 1, source | 10 / 8 | 0 / 0 |
| Hashed | Fixed norm 5, source | 20 / 20 | 20 / 20 |
| Hashed | AUTO-S, source | 0 / 0 | 0 / 0 |
| Hashed | Joint norm, source | 20 / 20 | 20 / 20 |
| Hashed | Combined (norms + AUTO-S), shift-aware | 20 / 20 | 20 / 20 |
| Digits | Fixed norm 1, source | 20 / 18 | 0 / 0 |
| Digits | Fixed norm 5, source | 20 / 19 | 20 / 19 |
| Digits | AUTO-S, source | 10 / 5 | 0 / 0 |
| Digits | AUTO-S, shift-aware | 2 / 2 | 0 / 0 |
| Digits | Combined (norms + AUTO-S), source | 20 / 19 | 20 / 19 |
| Digits | Combined (norms + AUTO-S), shift-aware | 20 / 20 | 20 / 20 |

: Supplementary comparison, 20 seed cases per row, margin 0. The
conservative concentration rule selected 0/20 under every policy and
representation.

A single fixed recipe at norm 5 recovers essentially full yield, so in this
benchmark joint search mainly avoids a poor norm. AUTO-S under the unchanged
schedule did not improve yield; this does not show that AUTO-S is inferior
after tuning or on its original vision/NLP tasks. Combined shift-aware minus
source-only yield was 0 (hashed; conservative interval [−0.1968, 0.1968]) and
+0.05 (digits; one case; [−0.1961, 0.2793]). These intervals are not adjusted
for the several supplementary contrasts.

![Supplementary successful yield by policy and uncertainty rule (margin 0, 20 seed cases per bar). C is the clipping norm; "All" searches both norms and AUTO-S. Bars labelled 0 abstained in every case; the concentration rule abstains for every policy.](figures/clipping_comparison.pdf)

### 5.5 Calibration of the validation bounds

An earlier simulation of the full 360-endpoint family gave simultaneous
coverage 0.880, 0.945 and 0.980 in three Gaussian clustered scenarios
(Monte Carlo SE 0.0230, 0.0161, 0.0099). A fresh simulation (seed 20261002,
200 draws per scenario) repeated the scenarios and added the concentration
bound. One rare-label draw had fewer than 20 records per class and is
excluded by the validity rule. Table 5 gives the results.

| Prevalence / households | Sandwich coverage | Exact 95% interval | Concentration coverage | Mean gap radius: sandwich / concentration |
|---|---:|---|---:|---|
| 0.10 / 100 | 173/199 (0.8693) | [0.8144, 0.9128] | 199/199 | 0.1404 / 1.1472 |
| 0.30 / 250 | 191/200 (0.9550) | [0.9163, 0.9792] | 200/200 | 0.0653 / 0.5901 |
| 0.50 / 250 | 194/200 (0.9700) | [0.9358, 0.9889] | 200/200 | 0.0486 / 0.5704 |

: Simultaneous coverage of the validation bounds (nominal 0.95).

The rare-label undercoverage reproduces: the sandwich rule is an asymptotic
heuristic, not a calibrated certificate. The concentration bound covered every
valid draw, with exact lower 95% limits of about 0.982. Its gap radii are about
8 to 12 times wider, and on ACS it abstained in every case (Table 4).
Neither rule gives useful, calibrated certification here.

The ACS validation cohorts are far from the failing regime. Positive rates
are about 0.34–0.41 in the validation states, and each 2,000-row cohort spans
1,097–1,243 household clusters. That is closest to the scenarios with
prevalence 0.30 and 0.50 and 250 households, where coverage was 0.955 and
0.970. A large coverage failure on ACS is therefore less likely, but the
Gaussian simulation does not validate the ACS survey design.

![Simultaneous coverage in the fresh calibration. Error bars are exact binomial 95% intervals for Monte Carlo coverage, not ACS intervals.](figures/calibration_followup.pdf)

## 6. Discussion

**What the audit shows.** On the examined ACS splits, whether a
utility-constrained DP-SGD recommendation exists depends mainly on the
clipping configuration and on how validation uncertainty is treated. At
ε = 2, the stronger of the two budgets tested, source-only joint search found
a passing candidate in every case. Once a
recommendation exists, it transferred to the held-out states almost always.
In the replication, shift-aware validation, proxy stress and automatic
clipping added no successful yield over competent source-only search. In the
supplement, shift-aware search gained one case of 20 in the digit
representation (interval [−0.1961, 0.2793]), which is consistent with no
effect and too small to establish a benefit. Shift-aware validation
sometimes recommended the weaker ε = 8 where source-only search had found an
ε = 2 candidate that also passed externally. These statements hold at the
frozen tolerance. Post hoc, at τ = 0.02, selected models do fail externally,
and shift-aware validation avoided some of those failures without a
significant difference (Section 5.3). A noise-only reading of
the norm-1 failures would be wrong. In the 2018 pilot more than half of
per-example gradients were clipped at norm 1, and in the 2017 replication
the base MLP's clipping gap alone nearly exhausted the tolerance.

**Practical implications.** Before attributing a utility shortfall to privacy
noise, compare a clipping-only control at the same configuration. Report
abstention together with selected-case failures; a rule can trade one for the
other without choosing better. Treat asymptotic AUC bounds as heuristics when
classes are rare or clusters are few. If the data are private, account for
the selection itself [7,12,13] and do not compare with a non-private reference
trained on the same records.

**Why the primary contrast is large.** The fixed baseline was the norm that
the pilot had already shown to sit near the tolerance, and under bounds it
carries the full search's 360-endpoint penalty. The primary contrast
therefore measures how badly a poor fixed configuration fares against search
under that design, not an intrinsic benefit of search. The supplement's fixed
norm-5 result makes this explicit, and post hoc the fixed baseline recovers at
τ = 0.05.

## 7. Limitations

* **Scope of data.** One task (ACSIncome), one source state, two years, and
  seven states in total. Seeds redraw cohorts from fixed archives, so
  intervals are conditional on those archives and splits; they say nothing
  about unseen states or populations.
* **Scope of models.** Small MLPs and logistic regression with a small fixed
  grid (two ε values, two norms, three recipes). There is no exhaustive or
  private hyperparameter search, and AUTO-S was not retuned.
* **Privacy.** Guarantees are per candidate and per realized cohort (Section
  3). The selection procedure, non-private reference, cohort construction and
  research release are not private. Noise comes from seeded, non-cryptographic
  generators chosen for reproducibility, which a deployment must not use.
* **Inference.** The sandwich bounds undercover in a rare-label scenario, and
  the concentration bound relies on assumptions that may fail for survey
  data. Neither models the ACS survey design.
* **Design.** The primary baseline (fixed recipe, norm 1) was chosen with
  knowledge of the pilot, and under bounds it carries the full search's
  360-endpoint family, so the primary contrast is design-dependent (Section 6).
  The headline conclusions also depend on the frozen gap tolerance τ = 0.03
  (Section 5.3).
  The supplement's states and year were already known when it was designed,
  and no protocol is independently registered. Several descriptive contrasts
  are unadjusted for multiplicity.
* **Reproduction.** Seeds fix the experimental design, not every
  floating-point result. A rerun in another software environment reproduced
  all decisions, with numeric differences of at most 2.3e-6 (Section 8). That
  rerun used the authors' own code; it is not an independent external
  reproduction.

## 8. Reproducibility statement

Protocols (JSON), code, per-model accounting, frozen choices, metrics, case
outcomes, manifests with launch hashes and Census archive checksums are
released with the paper. Raw Census archives are downloaded from the official
source at run time and are not redistributed. A separate claim-to-evidence
register maps each number in this paper to its artefact. A script recomputes
those numbers from the raw rows and is part of the test suite.

For this revision every stage was rerun from its committed protocol in a
different software environment (Python 3.11, torch 2.15.0, Opacus 1.6.0),
with Census archives downloaded afresh; all archive checksums matched. The
synthetic stages, the 2018 pilot and the calibration simulations reproduced
bit-for-bit. In the 2017 runs every selection, abstention and success
outcome, and both primary results, were identical. Numeric values (AUCs,
standard errors and bounds) differed by at most 2.3e-6, consistent with a few
tied score pairs changing order.
Recomputing every number in this paper from the rerun outputs gives the
same values at the precision printed.

This is a fresh computational rerun of the released code, carried out
within the same AI-assisted workflow that produced the study. It is not an
independent reproduction. No external researcher has yet reimplemented
or rerun the study.

## Declarations

**Author and affiliation:** Ghobikan Aravindan, Independent Researcher, London,
United Kingdom.

**Author contributions:** Ghobikan Aravindan initiated the continuation of
the earlier research, directed the project and takes responsibility for the
final work. AI assistance is described below.

**Funding:** No external funding was received.

**Competing interests:** The author declares no competing interests.

**Code availability:** https://github.com/Ghobi-A/dp-insurance

**Data availability:** The study uses publicly available 2017 and 2018 US
Census American Community Survey PUMS data [28,29]. Download and preparation
instructions are provided in the repository.

**Prior work:** The author's 2023 MSc dissertation [8] is cited as research
background. Its repository/deposit status has not been established.

**AI assistance:** Generative AI (Claude Code) assisted with experimental
design, implementation, analysis and manuscript preparation. The author
is responsible for the final work.

**Acknowledgements:** The author thanks Nikos Komninos for supervising the
2023 MSc dissertation that motivated this line of research.

## References

1. Dwork, C., McSherry, F., Nissim, K., Smith, A. (2006). *Calibrating Noise to
   Sensitivity in Private Data Analysis*. Theory of Cryptography Conference
   (TCC), LNCS 3876, 265–284.
2. Dwork, C., Kenthapadi, K., McSherry, F., Mironov, I., Naor, M. (2006). *Our
   Data, Ourselves: Privacy via Distributed Noise Generation*. EUROCRYPT,
   LNCS 4004, 486–503.
3. Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar,
   K., Zhang, L. (2016). *Deep Learning with Differential Privacy*. ACM CCS,
   308–318. https://arxiv.org/abs/1607.00133
4. Mironov, I. (2017). *Rényi Differential Privacy*. IEEE CSF, 263–275.
   https://arxiv.org/abs/1702.07476
5. Yousefpour, A., Shilov, I., Sablayrolles, A., et al. (2021). *Opacus:
   User-Friendly Differential Privacy Library in PyTorch*.
   https://arxiv.org/abs/2109.12298
6. Morsbach, F., Reubold, J., Strufe, T. (2024). *R+R: Understanding
   Hyperparameter Effects in DP-SGD*. ACSAC. https://arxiv.org/abs/2411.02051
7. Mohapatra, S., Sasy, S., He, X., Kamath, G., Thakkar, O. (2022). *The Role
   of Adaptive Optimizers for Honest Private Hyperparameter Selection*. AAAI,
   36(7), 7806–7813. https://arxiv.org/abs/2111.04906
8. Aravindan, G. (2023). *Balancing Privacy To Utility: A Survey of
   Differential Privacy and Noise Mechanisms in Health Insurance Data*.
   MSc dissertation (Data Science), Division of Data Science, School of Science
   and Technology, City University, London. Repository status unconfirmed.
9. Ponomareva, N., Hazimeh, H., Kurakin, A., Xu, Z., Denison, C., McMahan,
   H. B., Vassilvitskii, S., Chien, S., Thakurta, A. (2023). *How to DP-fy ML:
   A Practical Guide to Machine Learning with Differential Privacy*. JAIR 77,
   1113–1201. https://arxiv.org/abs/2303.00654
10. Bu, Z., Wang, Y.-X., Zha, S., Karypis, G. (2023). *Automatic Clipping:
    Differentially Private Deep Learning Made Easier and Stronger*. NeurIPS.
    https://arxiv.org/abs/2206.07136
11. Tramèr, F., Boneh, D. (2021). *Differentially Private Learning Needs Better
    Features (or Much More Data)*. ICLR. https://arxiv.org/abs/2011.11660
12. Liu, J., Talwar, K. (2019). *Private Selection from Private Candidates*.
    STOC, 298–309. https://arxiv.org/abs/1811.07971
13. Papernot, N., Steinke, T. (2022). *Hyperparameter Tuning with Renyi
    Differential Privacy*. ICLR. https://arxiv.org/abs/2110.03620
14. Koskela, A., Kulkarni, T. (2023). *Practical Differentially Private
    Hyperparameter Tuning with Subsampling*. NeurIPS.
    https://papers.neurips.cc/paper_files/paper/2023/file/59b9582cd35f555ea8415030073e7b22-Paper-Conference.pdf
15. Panda, A., Tang, X., Mahloujifar, S., Sehwag, V., Mittal, P. (2024). *A New
    Linear Scaling Rule for Private Adaptive Hyperparameter Optimization*.
    ICML. https://proceedings.mlr.press/v235/panda24a.html
16. Ligett, K., Neel, S., Roth, A., Waggoner, B., Wu, Z. S. (2017). *Accuracy
    First: Selecting a Differential Privacy Level for Accuracy-Constrained
    ERM*. NeurIPS. https://arxiv.org/abs/1705.10829
17. Whitehouse, J., Wu, Z. S., Ramdas, A., Rogers, R. (2022). *Brownian Noise
    Reduction: Maximizing Privacy Subject to Accuracy Constraints*. NeurIPS.
    https://arxiv.org/abs/2206.07234
18. Jiang, B., Zhang, W., Lu, D., Du, J., Sharma, S., Yan, Q. (2025). *Meeting
    Utility Constraints in Differential Privacy: A Privacy-Boosting Approach*.
    IEEE Symposium on Security and Privacy (venue as stated on the arXiv
    record). https://arxiv.org/abs/2412.10612
19. Blanco-Justicia, A., Sánchez, D., Domingo-Ferrer, J., Muralidhar, K.
    (2023; online 2022). *A Critical Review on the Use (and Misuse) of
    Differential Privacy in Machine Learning*. ACM Computing Surveys 55(8).
    https://doi.org/10.1145/3547139
20. Gulrajani, I., Lopez-Paz, D. (2021). *In Search of Lost Domain
    Generalization*. ICLR. https://arxiv.org/abs/2007.01434
21. Ding, F., Hardt, M., Miller, J., Schmidt, L. (2021). *Retiring Adult: New
    Datasets for Fair Machine Learning*. NeurIPS.
    https://arxiv.org/abs/2108.04884
22. Mahajan, D., Tople, S., Sharma, A. (2021). *The Connection between
    Out-of-Distribution Generalization and Privacy of ML Models*.
    https://arxiv.org/abs/2110.03369
23. Zhang, C., Pang, J., Mauw, S. (2025). *Spurious Privacy Leakage in Neural
    Networks*. TMLR. https://arxiv.org/abs/2505.20095
24. Bagdasaryan, E., Poursaeed, O., Shmatikov, V. (2019). *Differential Privacy
    Has Disparate Impact on Model Accuracy*. NeurIPS.
    https://arxiv.org/abs/1905.12101
25. Jarin, I., Eshete, B. (2022). *DP-UTIL: Comprehensive Utility Analysis of
    Differential Privacy in Machine Learning*. CODASPY.
    https://arxiv.org/abs/2112.12998
26. Hu, Y., Wu, F., Xian, R., Liu, Y., Zakynthinou, L., Kamath, P., Zhang, C.,
    Forsyth, D. (2025). *Empirical Privacy Variance*. ICML, PMLR 267,
    24761–24804. https://arxiv.org/abs/2503.12314
27. Balle, B., Barthe, G., Gaboardi, M., Hsu, J., Sato, T. (2020). *Hypothesis
    Testing Interpretations and Renyi Differential Privacy*. AISTATS, PMLR 108,
    2496–2506. https://arxiv.org/abs/1905.09982
28. U.S. Census Bureau. *American Community Survey 2017 1-Year PUMS person
    files*. https://www2.census.gov/programs-surveys/acs/data/pums/2017/1-Year/
29. U.S. Census Bureau. *American Community Survey 2018 1-Year PUMS person
    files*. https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/
30. DeLong, E. R., DeLong, D. M., Clarke-Pearson, D. L. (1988). *Comparing the
    Areas under Two or More Correlated Receiver Operating Characteristic
    Curves: A Nonparametric Approach*. Biometrics 44(3), 837–845.
31. Obuchowski, N. A. (1997). *Nonparametric Analysis of Clustered ROC Curve
    Data*. Biometrics 53(2), 567–578.
32. McDiarmid, C. (1989). *On the Method of Bounded Differences*. Surveys in
    Combinatorics, LMS Lecture Note Series 141, 148–188.
33. Clopper, C. J., Pearson, E. S. (1934). *The Use of Confidence or Fiducial
    Limits Illustrated in the Case of the Binomial*. Biometrika 26(4), 404–413.
