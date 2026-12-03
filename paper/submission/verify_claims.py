"""Recompute every quantitative manuscript claim from committed artefacts.

Each claim is recomputed from the saved per-row results (metrics, decisions,
cases, accounting manifests, calibration JSON). The script then checks that
the formatted value appears verbatim in ``paper/proxy_shift_manuscript.md``,
ignoring line breaks. It trains nothing and downloads nothing.

    python paper/submission/verify_claims.py            # check only
    python paper/submission/verify_claims.py --write    # also refresh CLAIM_EVIDENCE.md

Exit status 1 means a claim no longer matches its evidence.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dp.selection_inference import exact_paired_yield  # noqa: E402

MANUSCRIPT = ROOT / "paper" / "proxy_shift_manuscript.md"
REGISTER = ROOT / "paper" / "submission" / "CLAIM_EVIDENCE.md"
PS = ROOT / "reports" / "publication_stage"
CS = ROOT / "reports" / "configuration_selection"
REPRESENTATIONS = {"hashed": "acs_replication", "digits": "acs_digits"}
SUPPLEMENT = {"hashed": "clipping_hashed", "digits": "clipping_digits"}


@dataclass
class Claim:
    section: str
    statement: str
    text: str  # must appear in the manuscript, whitespace-normalised
    evidence: str


def num(value: float, digits: int) -> str:
    """Fixed-decimal display with a Unicode minus, as typeset in the manuscript."""
    return f"{value:.{digits}f}".replace("-", "−")


def frac(k: int, n: int, sep: str = "/") -> str:
    return f"{k}{sep}{n}"


def accounting(stage: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads((stage / "manifest.json").read_text())["accounting"])


def counts(cases: pd.DataFrame, policy: str, bounds, margin: float = 0.0, rule=None):
    part = cases[(cases.policy == policy) & (cases.safety_margin == margin)]
    part = part[part.uncertainty_bounds == bounds] if rule is None else part[part.bound_rule == rule]
    if len(part) != 20:
        raise AssertionError(f"{policy}: expected 20 seed cases, found {len(part)}")
    return int(part.selected.sum()), int(part.successful.sum())


def development_and_confirmation(claims: list[Claim]) -> None:
    dev_m = pd.read_csv(PS / "clipping_development" / "metrics.csv")
    dev_d = pd.read_csv(PS / "clipping_development" / "decisions.csv")
    t = dev_m[(dev_m.partition == "test") & (dev_m.environment == "proxy_0")
              & (dev_m.requested_epsilon == 2)]
    means = t.groupby("clip_norm")[["total_interaction", "clipping_interaction",
                                    "noise_interaction"]].mean()
    ev = "reports/publication_stage/clipping_development/metrics.csv (test, proxy_0, ε=2; mean of 10 seed×strength rows)"
    claims += [
        Claim("5.1", "Total interaction, norm 0.5", f"by {num(means.loc[0.5, 'total_interaction'], 5)} AUC at norm 0.5", ev),
        Claim("5.1", "Clipping component, norm 0.5", f"{num(means.loc[0.5, 'clipping_interaction'], 5)} was clipping", ev),
        Claim("5.1", "Noise component, norm 0.5", f"{num(means.loc[0.5, 'noise_interaction'], 5)} added noise", ev),
        Claim("5.1", "Interaction, norms 1 and 5",
              f"At norm 1 the interaction was {num(means.loc[1.0, 'total_interaction'], 5)}, and at norm 5 it was {num(means.loc[5.0, 'total_interaction'], 5)}", ev),
    ]

    def dev_failures(rule: str, clip: float, bounds: bool):
        part = dev_d[(dev_d.rule == rule) & (dev_d.clip_norm == clip) & (dev_d.uncertainty_bounds == bounds)]
        selected = part[~part.abstained]
        cases = part.groupby(["seed", "strength"]).abstained.first()
        return int((~cases).sum()), len(cases), int(selected.failed.sum()), len(selected)

    _, _, f05, n05 = dev_failures("source_only", 0.5, False)
    others = {dev_failures("source_only", c, False)[2:] for c in (1.0, 2.0, 5.0)}
    if len(others) != 1:
        raise AssertionError("source-only failures differ across norms 1, 2, 5")
    (f_hi, n_hi), = others
    sel, n_cases, pf, pn = dev_failures("proxy_stress", 0.5, False)
    identical = all(
        (dev_d[dev_d.uncertainty_bounds].sort_values(["seed", "strength", "clip_norm", "rule", "environment"])
         .selected_epsilon.fillna(-1).to_numpy()
         == dev_d[~dev_d.uncertainty_bounds].sort_values(["seed", "strength", "clip_norm", "rule", "environment"])
         .selected_epsilon.fillna(-1).to_numpy())
    )
    ev = "reports/publication_stage/clipping_development/decisions.csv"
    claims += [
        Claim("5.1", "Source-only held-out failures by norm",
              f"failed in {frac(f05, n05)} held-out evaluations at norm 0.5 and {frac(f_hi, n_hi)} at norms 1, 2 and 5", ev),
        Claim("5.1", "Proxy stress at norm 0.5",
              f"abstained in {n_cases - sel} of {n_cases} cases and failed {pf} of the remaining {pn} evaluations", ev),
    ]
    if identical:
        claims.append(Claim("5.1", "Point and bounded development choices identical",
                            "Point and bounded rules made identical choices", ev))

    conf_m = pd.read_csv(PS / "confirmation" / "metrics.csv")
    conf_d = pd.read_csv(PS / "confirmation" / "decisions.csv")
    t = conf_m[(conf_m.partition == "test") & (conf_m.environment == "proxy_0")
               & (conf_m.requested_epsilon == 2) & (conf_m.strength == 0.9)]
    wide = t.pivot(index="seed", columns="clip_norm", values="total_interaction")
    diff = (wide[1.0] - wide[5.0]).to_numpy()
    lo, hi = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    p = stats.ttest_1samp(diff, 0).pvalue
    ev = "reports/publication_stage/confirmation/metrics.csv (paired over 20 seeds); primary_result.json"
    primary = json.loads((PS / "confirmation" / "primary_result.json").read_text())
    if not np.isclose(primary["mean_primary_contrast"], diff.mean(), rtol=0, atol=1e-12):
        raise AssertionError("primary_result.json disagrees with metrics.csv")
    claims += [
        Claim("5.1", "Primary contrast estimate", f"{num(diff.mean(), 6)} AUC", ev),
        Claim("5.1", "Primary 95% CI", f"[{num(lo, 6)}, {num(hi, 6)}]", ev),
        Claim("5.1", "Primary p-value", f"p = {num(p, 6)}", ev),
        Claim("5.1", "Seeds with positive contrast", f"{int((diff > 0).sum())}/{len(diff)} seeds positive", ev),
    ]
    fails = {}
    for clip in (1.0, 5.0):
        part = conf_d[(conf_d.clip_norm == clip) & ~conf_d.abstained]
        fails[clip] = (int(part[part.rule == "source_only"].failed.sum()),
                       len(part[(part.rule == "source_only") & ~part.uncertainty_bounds]))
    same = conf_d.pivot_table(index=["seed", "clip_norm"], columns=["rule", "uncertainty_bounds"],
                              values="selected_epsilon", aggfunc="first").nunique(axis=1).eq(1).all()
    if not same:
        raise AssertionError("confirmation rules no longer make identical choices")
    claims.append(Claim("5.1", "Confirmation held-out failures (identical choices across rules)",
                        f"failures were {fails[1.0][0] // 2}/{fails[1.0][1]} at norm 1 and {fails[5.0][0] // 2}/{fails[5.0][1]} at norm 5",
                        "reports/publication_stage/confirmation/decisions.csv"))
    protocol = json.loads((PS / "confirmation" / "protocol.json").read_text())["primary"]
    sd = protocol["development_paired_sd"]
    n_needed = int(np.ceil(((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * sd / 0.01) ** 2))
    claims += [
        Claim("4.5", "Development paired SD", f"development paired SD of {sd:.4f}",
              "reports/publication_stage/confirmation/protocol.json"),
        Claim("4.5", "Normal-approximation seeds for 80% power", f"about {n_needed} seeds would give 80% power",
              "computed from protocol.json (0.01 effect, two-sided 0.05)"),
    ]


def pilot(claims: list[Claim]) -> None:
    m = pd.read_csv(PS / "acs_external" / "metrics.csv")
    d = pd.read_csv(PS / "acs_external" / "decisions.csv")
    t = m[(m.partition == "test") & (m.requested_epsilon == 2)]
    g = t.groupby(["clip_norm", "environment"])[["reference_auc", "auc"]].mean()
    ev = "reports/publication_stage/acs_external/metrics.csv (test, ε=2, mean over 5 seeds)"
    claims += [
        Claim("5.2", "Pilot source-test reference AUC", f"was {num(g.loc[(1.0, 'source'), 'reference_auc'], 5)} for the reference", ev),
        Claim("5.2", "Pilot private source AUC by norm",
              f"It was {num(g.loc[(1.0, 'source'), 'auc'], 5)} for the private model at norm 1 and {num(g.loc[(5.0, 'source'), 'auc'], 5)} at norm 5", ev),
        Claim("5.2", "Pilot external private AUC, norm 5",
              f"{num(g.loc[(5.0, 'state_AZ'), 'auc'], 5)} in AZ and {num(g.loc[(5.0, 'state_NV'), 'auc'], 5)} in NV", ev),
        Claim("5.2", "Pilot external reference AUC",
              f"reference means {num(g.loc[(5.0, 'state_AZ'), 'reference_auc'], 5)} and {num(g.loc[(5.0, 'state_NV'), 'reference_auc'], 5)}", ev),
    ]
    acc = accounting(PS / "acs_external")
    rate = acc[acc.condition == "clipped"].groupby("clip_norm").clip_rate.mean()
    claims.append(Claim("5.2", "Clipping rates in clipping-only controls",
                        f"{100 * rate[1.0]:.1f}% at norm 1 and {100 * rate[5.0]:.2f}% at norm 5",
                        "reports/publication_stage/acs_external/manifest.json accounting.clip_rate"))

    def rule(rule_name, clip, bounds):
        part = d[(d.rule == rule_name) & (d.clip_norm == clip) & (d.uncertainty_bounds == bounds)]
        cases = part.groupby("seed").abstained.first()
        selected = part[~part.abstained]
        return int((~cases).sum()), int(selected.failed.sum()), len(selected)

    if any(rule(r, 1.0, True)[0] for r in ("source_only", "natural_shift", "proxy_stress")):
        raise AssertionError("bounded norm-1 pilot rules no longer abstain everywhere")
    sel, f, n = rule("source_only", 1.0, False)
    words = {1: "one", 3: "three", 6: "six", 10: "ten", 5: "five"}
    claims.append(Claim("5.2", "Pilot norm-1 point source-only",
                        f"chose {words[sel]} seeds and failed {words[f]} of {words[n]} external evaluations",
                        "reports/publication_stage/acs_external/decisions.csv"))
    norm5 = [rule(r, 5.0, b) for r in ("source_only", "natural_shift", "proxy_stress") for b in (False, True)]
    if {x for x in norm5} != {(5, 0, 10)}:
        raise AssertionError("pilot norm-5 outcomes changed")
    claims.append(Claim("5.2", "Pilot norm-5 outcomes", "every rule chose all five seeds and all ten external evaluations passed",
                        "reports/publication_stage/acs_external/decisions.csv"))
    boot = json.loads((PS / "acs_bootstrap.json").read_text())
    claims.append(Claim("5.2", "Influence vs bootstrap gap upper bounds",
                        f"gap upper bound was {num(boot['influence_marginal']['gap_upper'], 5)} and a 999-replicate paired household bootstrap gave {num(boot['bootstrap_marginal']['marginal_gap_upper'], 5)}",
                        "reports/publication_stage/acs_bootstrap.json"))


def replication(claims: list[Claim]) -> None:
    cases = {r: pd.read_csv(CS / s / "cases.csv") for r, s in REPRESENTATIONS.items()}
    fits = sum(len(accounting(CS / s)) for s in REPRESENTATIONS.values())
    claims.append(Claim("Abstract", "Replication fits", f"{fits} model fits",
                        "accounting entries in reports/configuration_selection/acs_{replication,digits}/manifest.json"))
    base = {r: counts(c, "epsilon_source", True)[1] for r, c in cases.items()}
    claims.append(Claim("Abstract", "Bounded fixed-recipe baseline yield",
                        f"{frac(base['hashed'], 20)} and {frac(base['digits'], 20)} seed cases",
                        "reports/configuration_selection/acs_*/cases.csv"))
    joint = ["joint_clip_source", "joint_clip_shift", "joint_recipe_source", "joint_recipe_shift", "joint_recipe_proxy"]
    if {counts(c, p, True) for c in cases.values() for p in joint} != {(20, 20)}:
        raise AssertionError("bounded joint policies no longer all 20/20")
    claims.append(Claim("Abstract", "Bounded joint policies", "succeeded in 20/20 under every validation rule",
                        "reports/configuration_selection/acs_*/cases.csv"))

    labels = [("epsilon_source", "Fixed recipe, ε only, source (primary baseline)"),
              ("joint_clip_source", "Joint norm, source"),
              ("joint_recipe_source", "Joint recipe, source"),
              ("joint_recipe_shift", "Joint recipe, shift-aware (primary)"),
              ("logistic_shift", "Logistic only, shift-aware")]
    for rep, c in cases.items():
        for policy, label in labels:
            ps, pk = counts(c, policy, False)
            bs, bk = counts(c, policy, True)
            claims.append(Claim("Table 2", f"{rep}: {policy}",
                                f"| {rep.capitalize()} | {label} | {ps} / {pk} | {bs} / {bk} |",
                                f"reports/configuration_selection/{REPRESENTATIONS[rep]}/cases.csv"))
    point = {r: counts(c, "epsilon_source", False)[1] for r, c in cases.items()}
    claims.append(Claim("5.3", "Point fixed-recipe baseline yield",
                        f"still succeeded in {frac(point['hashed'], 20)} and {frac(point['digits'], 20)} cases",
                        "reports/configuration_selection/acs_*/cases.csv"))

    exact, primary = {}, {}
    for rep, c in cases.items():
        z = c[(c.uncertainty_bounds) & (c.safety_margin == 0)].pivot(index="seed", columns="policy", values="successful").astype(int)
        exact[rep] = exact_paired_yield(z.joint_recipe_shift.to_numpy(), z.epsilon_source.to_numpy())
        primary[rep] = json.loads((CS / REPRESENTATIONS[rep] / "primary_result.json").read_text())
        if not np.isclose(primary[rep]["difference"], exact[rep]["difference"]):
            raise AssertionError("primary_result.json disagrees with cases.csv")
    claims += [
        Claim("5.3", "Primary yield contrast",
              f"+{exact['hashed']['difference']:.2f} (hashed) and +{exact['digits']['difference']:.2f} (digits)",
              "cases.csv; primary_result.json"),
        Claim("5.3", "Supplementary conservative intervals",
              f"[{exact['hashed']['ci95_lower']:.4f}, {exact['hashed']['ci95_upper']:.4f}] and [{exact['digits']['ci95_lower']:.4f}, {exact['digits']['ci95_upper']:.4f}]",
              "recomputed with dp.selection_inference.exact_paired_yield; supplementary_exact_yield.json"),
    ]
    if primary["hashed"]["interval_supported"]:
        raise AssertionError("hashed primary t interval is no longer degenerate")

    bounded_selected = bounded_failed = 0
    for c in cases.values():
        s = c[c.uncertainty_bounds & c.selected]
        bounded_selected += len(s)
        bounded_failed += int(s.failed_any.sum())
    if bounded_failed:
        raise AssertionError("a selected bounded case failed externally")
    claims.append(Claim("5.3", "Selected bounded cases, all policies and margins",
                        f"every one of the {bounded_selected} selected bounded policy outcomes passed both test states",
                        "reports/configuration_selection/acs_*/cases.csv"))
    p0 = {r: c[(~c.uncertainty_bounds) & (c.safety_margin == 0) & c.selected] for r, c in cases.items()}
    dfail = p0["digits"][p0["digits"].failed_any].policy.value_counts()
    if int(p0["hashed"].failed_any.sum()):
        raise AssertionError("a hashed point case now fails")
    claims.append(Claim("5.3", "Point selected failures at margin 0",
                        f"{int(dfail.sum())} of {len(p0['digits'])} selected digit cases failed (fixed recipe source-only {dfail['epsilon_source']}, fixed recipe shift-aware {dfail['epsilon_shift']}, logistic {dfail['logistic_shift']}) and none of {len(p0['hashed'])} hashed cases did",
                        "reports/configuration_selection/acs_*/cases.csv"))

    m = pd.read_csv(CS / "acs_replication" / "metrics.csv")
    t = m[(m.partition == "test") & (m.environment == "source") & (m.recipe == "mlp_base") & (m.requested_epsilon == 2)]
    gaps = t.groupby("clip_norm")[["clipping_gap", "noise_gap"]].mean()
    ev = "reports/configuration_selection/acs_replication/metrics.csv (test source, base MLP, ε=2)"
    claims += [
        Claim("5.3", "Clipping gap at norm 1", f"mean source clipping gap at ε = 2 was {num(gaps.loc[1.0, 'clipping_gap'], 5)}", ev),
        Claim("5.3", "Clipping gap at norm 5 and noise gaps",
              f"At norm 5 it was {num(gaps.loc[5.0, 'clipping_gap'], 5)}, while the added-noise gap rose from {num(gaps.loc[1.0, 'noise_gap'], 5)} to {num(gaps.loc[5.0, 'noise_gap'], 5)}", ev),
    ]

    chosen = []
    for rep, stage in REPRESENTATIONS.items():
        for path in glob.glob(str(CS / stage / "frozen_seed*.json")):
            for choice in json.loads(Path(path).read_text())["choices"]:
                if choice["uncertainty_bounds"] and choice["safety_margin"] == 0 and choice["selected_candidate"]:
                    recipe, clip, eps = choice["selected_candidate"].split(":")
                    chosen.append((rep, choice["policy"], recipe, clip, eps))
    chosen = pd.DataFrame(chosen, columns=["rep", "policy", "recipe", "clip", "eps"])
    src = chosen[chosen.policy == "joint_recipe_source"]
    if set(src.eps) != {"E2"} or len(src) != 40:
        raise AssertionError("source-only joint search no longer always chooses ε=2")
    shift8 = chosen[(chosen.policy == "joint_recipe_shift") & (chosen.eps == "E8")].rep.value_counts()
    base5 = src[(src["recipe"] == "mlp_base") & (src["clip"] == "C5")].rep.value_counts()
    ev = "reports/configuration_selection/acs_*/frozen_seed*.json (bounded, margin 0)"
    claims += [
        Claim("5.3", "Source-only joint search budget", "Source-only joint search chose ε = 2 in all 20 cases under both representations", ev),
        Claim("5.3", "Shift-aware joint search chose ε = 8",
              f"chose the weaker ε = 8 in {shift8['hashed']} (hashed) and {shift8['digits']} (digits) of 20 cases", ev),
        Claim("5.3", "Selected recipe under bounds", f"({base5['hashed']}/20 hashed, {base5['digits']}/20 digits", ev),
    ]
    for c in cases.values():
        for policy in ("joint_recipe_source", "joint_recipe_shift"):
            if counts(c, policy, True, 0.01) != (20, 20):
                raise AssertionError("margin 0.01 joint outcome changed")
    claims.append(Claim("5.3", "Margin 0.01 joint policies", "With margin 0.01 the joint source-only and shift-aware policies still succeeded in 20/20",
                        "reports/configuration_selection/acs_*/cases.csv"))

    acc = pd.concat([accounting(CS / s) for s in REPRESENTATIONS.values()])
    dp = acc[acc.condition == "dpsgd"]
    rng = dp.groupby("requested_epsilon").achieved_epsilon.agg(["min", "max"])
    if not np.allclose(dp.sample_rate, 1 / 12) or dp.empty_steps.max() != 0 or (dp.delta != 1e-5).any():
        raise AssertionError("accounting parameters changed")
    claims += [
        Claim("4.1", "Achieved ε, requested 2", f"between {rng.loc[2.0, 'min']:.4f} and {rng.loc[2.0, 'max']:.4f} for requested ε = 2",
              "accounting in acs_*/manifest.json"),
        Claim("4.1", "Achieved ε, requested 8", f"between {rng.loc[8.0, 'min']:.4f} and {rng.loc[8.0, 'max']:.4f} for requested ε = 8",
              "accounting in acs_*/manifest.json"),
        Claim("4.1", "Sampling rate and expected batch", "expected batch of 3,000/12 = 250 (sampling rate 1/12)",
              "accounting sample_rate = 1/12 in every DP fit"),
    ]
    val = m[m.partition == "validation"]
    claims.append(Claim("5.5", "Household clusters per ACS validation cohort",
                        f"spans {val.clusters.min():,}–{val.clusters.max():,} household clusters",
                        "acs_replication/metrics.csv clusters column (validation rows)"))
    family = {int(f) for f in m.family.unique()}
    if family != {360}:
        raise AssertionError("Bonferroni family changed")
    claims.append(Claim("4.4", "Common Bonferroni family", "3 possible references = 360", "acs_replication/metrics.csv family column"))


def supplement(claims: list[Claim]) -> None:
    cases = {r: pd.read_csv(CS / s / "cases.csv") for r, s in SUPPLEMENT.items()}
    fits = sum(len(accounting(CS / s)) for s in SUPPLEMENT.values())
    claims.append(Claim("Abstract", "Supplement fits", f"A {fits}-fit supplement", "accounting in clipping_*/manifest.json"))
    c5 = {r: counts(c, "standard_c5_source", None, rule="sandwich")[1] for r, c in cases.items()}
    claims.append(Claim("Abstract", "Fixed norm 5 under sandwich bounds",
                        f"already achieves {min(c5.values())}/20 or {max(c5.values())}/20 under the asymptotic bounds",
                        "reports/configuration_selection/clipping_*/cases.csv"))
    rows = {"hashed": [("standard_c1_source", "Fixed norm 1, source"), ("standard_c5_source", "Fixed norm 5, source"),
                       ("auto_s_source", "AUTO-S, source"), ("standard_joint_source", "Joint norm, source"),
                       ("combined_shift", "Combined (norms + AUTO-S), shift-aware")],
            "digits": [("standard_c1_source", "Fixed norm 1, source"), ("standard_c5_source", "Fixed norm 5, source"),
                       ("auto_s_source", "AUTO-S, source"), ("auto_s_shift", "AUTO-S, shift-aware"),
                       ("combined_source", "Combined (norms + AUTO-S), source"),
                       ("combined_shift", "Combined (norms + AUTO-S), shift-aware")]}
    for rep, items in rows.items():
        for policy, label in items:
            ps, pk = counts(cases[rep], policy, None, rule="point")
            ss, sk = counts(cases[rep], policy, None, rule="sandwich")
            claims.append(Claim("Table 4", f"{rep}: {policy}", f"| {rep.capitalize()} | {label} | {ps} / {pk} | {ss} / {sk} |",
                                f"reports/configuration_selection/{SUPPLEMENT[rep]}/cases.csv"))
    conc = pd.concat(cases.values())
    conc = conc[(conc.bound_rule == "concentration") & (conc.safety_margin == 0)]
    if int(conc.selected.sum()):
        raise AssertionError("concentration rule no longer abstains everywhere")
    claims.append(Claim("Table 4", "Concentration rule abstains", "The conservative concentration rule selected 0/20 under every policy and representation",
                        "reports/configuration_selection/clipping_*/cases.csv"))
    out = {}
    for rep, c in cases.items():
        z = c[(c.bound_rule == "point") & (c.safety_margin == 0)].pivot(index="seed", columns="policy", values="successful").astype(int)
        out[rep] = exact_paired_yield(z.combined_shift.to_numpy(), z.combined_source.to_numpy())
    claims.append(Claim("5.4", "Combined shift-aware minus source-only",
                        f"was {out['hashed']['difference']:.0f} (hashed; conservative interval [{num(out['hashed']['ci95_lower'], 4)}, {num(out['hashed']['ci95_upper'], 4)}]) and +{out['digits']['difference']:.2f} (digits; one case; [{num(out['digits']['ci95_lower'], 4)}, {num(out['digits']['ci95_upper'], 4)}])",
                        "recomputed from clipping_*/cases.csv; supplementary_contrasts.json"))


def calibration(claims: list[Claim]) -> None:
    old = json.loads((CS / "calibration.json").read_text())["scenarios"]
    claims += [
        Claim("5.5", "Earlier simultaneous coverage",
              f"coverage {old[0]['simultaneous_coverage']:.3f}, {old[1]['simultaneous_coverage']:.3f} and {old[2]['simultaneous_coverage']:.3f}",
              "reports/configuration_selection/calibration.json"),
        Claim("5.5", "Earlier Monte Carlo SEs",
              f"(Monte Carlo SE {old[0]['monte_carlo_se']:.4f}, {old[1]['monte_carlo_se']:.4f}, {old[2]['monte_carlo_se']:.4f})",
              "reports/configuration_selection/calibration.json"),
    ]
    new = json.loads((CS / "calibration_followup.json").read_text())["scenarios"]
    lows, ratios = [], []
    for s in new:
        sw, cc = s["methods"]["sandwich"], s["methods"]["concentration"]
        n = s["valid_repetitions"]
        lo, hi = sw["coverage_ci95"]
        claims.append(Claim("Table 5", f"Prevalence {s['class_prevalence']}",
                            f"| {s['class_prevalence']:.2f} / {s['n_households']} | {sw['covered']}/{n} ({sw['simultaneous_coverage']:.4f}) | [{lo:.4f}, {hi:.4f}] | {cc['covered']}/{n} | {sw['mean_gap_radius']:.4f} / {cc['mean_gap_radius']:.4f} |",
                            "reports/configuration_selection/calibration_followup.json"))
        lows.append(cc["coverage_ci95"][0])
        ratios.append(cc["mean_gap_radius"] / sw["mean_gap_radius"])
    rare = new[0]["methods"]["sandwich"]
    claims += [
        Claim("Abstract", "Rare-label sandwich coverage",
              f"{rare['covered']}/{new[0]['valid_repetitions']} = {rare['simultaneous_coverage']:.3f}",
              "reports/configuration_selection/calibration_followup.json"),
        Claim("5.5", "Concentration exact lower limits", f"exact lower 95% limits of about {np.mean(lows):.3f}",
              "calibration_followup.json coverage_ci95"),
        Claim("5.5", "Concentration/sandwich radius ratio",
              f"about {round(min(ratios))} to {round(max(ratios))} times wider",
              "calibration_followup.json mean_gap_radius"),
    ]


def stages(claims: list[Claim]) -> None:
    rows = [("Synthetic development", PS / "clipping_development"), ("ACS pilot", PS / "acs_external"),
            ("Synthetic confirmation", PS / "confirmation")]
    for label, path in rows:
        acc = accounting(path)
        seeds = sorted(acc.seed.unique())
        claims.append(Claim("Table 1", f"{label} seeds and fits",
                            f"| {seeds[0]}–{seeds[-1]} | {len(acc)} |", f"{path.relative_to(ROOT)}/manifest.json"))
    for label, group in (("ACS replication", REPRESENTATIONS), ("AUTO-S supplement", SUPPLEMENT)):
        acc = pd.concat([accounting(CS / s) for s in group.values()])
        seeds = sorted(acc.seed.unique())
        claims.append(Claim("Table 1", f"{label} seeds and fits", f"| {seeds[0]}–{seeds[-1]} | {len(acc)} |",
                            "reports/configuration_selection/*/manifest.json"))


def provenance(claims: list[Claim]) -> list[str]:
    """Public commit order; skipped (and reported) outside a git checkout."""
    problems = []
    pairs = [("3871f7c", "fd97b5b", "replication protocol precedes its results"),
             ("9fe7889", "5547134", "supplement protocol precedes its results")]
    def have(sha: str) -> bool:
        return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=ROOT,
                              capture_output=True).returncode == 0

    try:
        shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT,
                                 capture_output=True, text=True).stdout.strip() == "true"
        needed = [sha for pair in pairs for sha in pair[:2]] + ["e2078e0"]
        if not all(have(sha) for sha in needed):
            raise OSError("incomplete history")
        for before, after, label in pairs:
            ok = subprocess.run(["git", "merge-base", "--is-ancestor", before, after], cwd=ROOT,
                                capture_output=True).returncode == 0
            if not ok and shallow:
                raise OSError("shallow history cannot establish ancestry")
            if not ok:
                problems.append(f"provenance: {label} ({before} -> {after}) not verified")
        added = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--",
                                "reports/publication_stage/confirmation/protocol.json"],
                               cwd=ROOT, capture_output=True, text=True).stdout.split()
        if added[-1:] != ["e2078e0"]:
            problems.append("provenance: confirmation protocol first-commit changed")
    except (OSError, IndexError):
        problems.append("provenance: git history unavailable; commit-order claims not checked")
    claims.append(Claim("4.5", "Public commit order", "precede the public result commits for the replication (`3871f7c`) and the supplement (`9fe7889`)",
                        "git merge-base --is-ancestor 3871f7c fd97b5b; 9fe7889 5547134"))
    claims.append(Claim("4.5", "Confirmation protocol published with results", "appears publicly only together with its results (`e2078e0`)",
                        "git log --diff-filter=A reports/publication_stage/confirmation/protocol.json"))
    return problems


def sensitivity(claims: list[Claim]) -> None:
    """Post hoc constraint sensitivity, from constraint_sensitivity.json."""
    path = CS / "constraint_sensitivity.json"
    data = json.loads(path.read_text())
    ev = "reports/configuration_selection/constraint_sensitivity.json (research/configuration_selection/constraint_sensitivity.py)"
    grid = pd.DataFrame(data["grid"])
    varies = grid.groupby(["representation", "bounds", "tau", "policy"]).successful.nunique()
    if (varies != 1).any():
        raise AssertionError("the AUC floor now changes an outcome")
    g = grid[grid.floor == 0.70].set_index(["representation", "policy", "bounds", "tau"]).successful
    labels = [("epsilon_source", "Fixed recipe, ε only, source"),
              ("joint_recipe_source", "Joint recipe, source"),
              ("joint_recipe_shift", "Joint recipe, shift-aware")]
    for rep in ("hashed", "digits"):
        for policy, label in labels:
            cells = " | ".join(f"{g[(rep, policy, True, t)]} / {g[(rep, policy, False, t)]}"
                               for t in (0.02, 0.03, 0.05))
            claims.append(Claim("Table 3", f"{rep}: {policy} by tolerance",
                                f"| {rep.capitalize()} | {label} | {cells} |", ev))
    slack = pd.DataFrame(data["external_slack_bounded_margin0"])
    claims += [
        Claim("5.3", "Floor slack of bounded joint selections",
              f"cleared it by at least {slack.floor_slack_min.min():.4f} AUC", ev),
        Claim("5.3", "Gap slack of bounded joint selections",
              f"smallest remaining gap slack in joint search was {slack.gap_slack_min.min():.4f}–{slack.gap_slack_min.max():.4f} AUC (median {slack.gap_slack_median.min():.4f}–{slack.gap_slack_median.max():.4f})", ev),
    ]
    t = {(r["representation"], r["bounds"]): r for r in data["shift_minus_source_at_tau_0.02"]}
    hp, dpt, hb = t[("hashed", False)], t[("digits", False)], t[("hashed", True)]
    if any(r["discordant_losses"] for r in t.values()):
        raise AssertionError("shift-aware search now does worse in some case")
    claims += [
        Claim("5.3", "Selected failures of source-only joint search at tau 0.02",
              f"Source-only joint search had {hp['source_selected_failures']} (hashed) and {dpt['source_selected_failures']} (digits) selected failures out of 20 under point estimates, and {hb['source_selected_failures']} (hashed) under bounds", ev),
        Claim("5.3", "Paired shift-aware gains at tau 0.02, point",
              f"paired gains were +{hp['difference']:.2f} [{num(hp['ci95_lower'], 4)}, {hp['ci95_upper']:.4f}] (hashed) and +{dpt['difference']:.2f} [{num(dpt['ci95_lower'], 4)}, {dpt['ci95_upper']:.4f}] (digits)", ev),
        Claim("5.3", "Budget chosen by shift-aware search at tau 0.02, point",
              f"still choosing ε = 2 in {hp['shift_selected_eps2']} and {dpt['shift_selected_eps2']} of 20 cases", ev),
        Claim("5.3", "Paired shift-aware gain at tau 0.02, bounds (hashed)",
              f"the hashed gain was +{hb['difference']:.2f} [{num(hb['ci95_lower'], 4)}, {hb['ci95_upper']:.4f}], but there it chose the weaker ε = 8 in {20 - hb['shift_selected_eps2']} of 20 cases", ev),
    ]


def classic_conversion(claims: list[Claim]) -> list[str]:
    """Epsilon under the classic RDP conversion, for the executed mechanisms."""
    try:
        from opacus.accountants import RDPAccountant
        from opacus.accountants.analysis.rdp import compute_rdp
    except ImportError:
        return ["accounting: opacus unavailable; classic-conversion epsilon not checked"]
    acc = pd.concat([accounting(CS / s) for s in REPRESENTATIONS.values()])
    dp = acc[acc.condition == "dpsgd"].drop_duplicates(["noise_multiplier", "sample_rate", "steps"])
    orders = np.array(RDPAccountant.DEFAULT_ALPHAS, dtype=float)
    classic = {}
    for row in dp.itertuples():
        rdp = np.array(compute_rdp(q=row.sample_rate, noise_multiplier=row.noise_multiplier,
                                   steps=int(row.steps), orders=orders))
        value = float(np.nanmin(rdp + np.log(1 / row.delta) / (orders - 1)))
        classic.setdefault(row.requested_epsilon, []).append(value)
    low2 = min(classic[2.0])
    high8 = max(classic[8.0])
    claims.append(Claim("4.1", "Classic RDP conversion of the executed mechanisms",
                        f"would report about {low2:.2f} and {high8:.1f} for the same mechanisms",
                        "recomputed from accounting (sigma, q, steps) with Opacus compute_rdp and the classic conversion"))
    return []


def collect() -> tuple[list[Claim], list[str]]:
    claims: list[Claim] = []
    development_and_confirmation(claims)
    pilot(claims)
    replication(claims)
    supplement(claims)
    calibration(claims)
    stages(claims)
    problems = provenance(claims)
    problems += classic_conversion(claims)
    sensitivity(claims)
    return claims, problems


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def render(claims: list[Claim]) -> str:
    lines = [
        "# Claim-to-evidence register",
        "",
        "Generated by `python paper/submission/verify_claims.py --write`. Every row is",
        "recomputed from the committed per-row artefacts and the quoted text is checked",
        "verbatim (ignoring line breaks) against `paper/proxy_shift_manuscript.md`.",
        "Interpretive claims and their boundaries are reviewed in `REVIEWER_REPORT.md`.",
        "",
        "| # | Section | Claim | Manuscript text (verified) | Evidence |",
        "|---:|---|---|---|---|",
    ]
    for i, c in enumerate(claims, 1):
        text = c.text.replace("|", "\\|")
        lines.append(f"| {i} | {c.section} | {c.statement} | `{text}` | {c.evidence} |")
    return "\n".join(lines) + "\n"


PDF = ROOT / "paper" / "submission" / "review_manuscript.pdf"
#: Checks that cannot run in this checkout are reported, not failed.
SKIPPED = ("provenance: git history unavailable", "pdf: pdftotext unavailable",
           "accounting: opacus unavailable")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def pdf_problems(claims: list[Claim]) -> list[str]:
    """Every number in every claim must also appear in the built PDF's text.

    Catches a PDF that was not rebuilt after the Markdown source changed. Skipped,
    with a reported reason, when ``pdftotext`` is not installed.
    """
    try:
        text = subprocess.run(["pdftotext", "-layout", str(PDF), "-"], capture_output=True,
                              text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ["pdf: pdftotext unavailable; PDF consistency not checked"]
    present = set(NUMBER.findall(text))
    problems = []
    for c in claims:
        absent = [n for n in NUMBER.findall(c.text) if n not in present]
        if absent:
            problems.append(f"pdf: {c.section} numbers {absent} missing from review_manuscript.pdf ({c.statement})")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="refresh CLAIM_EVIDENCE.md")
    args = parser.parse_args(argv)
    claims, problems = collect()
    manuscript = normalise(MANUSCRIPT.read_text())
    missing = [c for c in claims if normalise(c.text) not in manuscript]
    for c in missing:
        problems.append(f"{c.section}: '{c.text}' not found in manuscript ({c.statement})")
    problems += pdf_problems(claims)
    if args.write:
        REGISTER.write_text(render(claims))
    skipped = [p for p in problems if p.startswith(SKIPPED)]
    failures = [p for p in problems if not p.startswith(SKIPPED)]
    for problem in skipped:
        print(f"SKIPPED {problem}")
    for problem in failures:
        print(f"MISMATCH {problem}")
    print(f"{len(claims)} claims recomputed; {len(missing)} not found in manuscript; "
          f"{len(failures) - len(missing)} other problems; {len(skipped)} checks skipped")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
