"""Post hoc constraint sensitivity and external slack for the 2017 ACS replication.

Re-runs the frozen selection rule (``dp.configuration_selection.select_configuration``)
on the *saved* validation metrics for alternative gap tolerances and AUC floors,
then scores the choices on the saved external-test metrics. Nothing is
retrained, and no committed result is changed.

Labelled post hoc: the tolerance 0.03 and floor 0.70 were frozen before the
study; the alternatives here were chosen after the results were known. At the
frozen values the script must reproduce the committed ``cases.csv`` exactly,
and it fails loudly otherwise.

    python research/configuration_selection/constraint_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dp.configuration_selection import select_configuration  # noqa: E402
from dp.selection_inference import exact_paired_yield  # noqa: E402

RUNS = {"hashed": "acs_replication", "digits": "acs_digits"}
FROZEN_TAU, FROZEN_FLOOR, CAP = 0.03, 0.70, 8.0
TAUS = (0.02, 0.03, 0.05)
FLOORS = (0.65, 0.70, 0.75)
POLICIES = ("epsilon_source", "joint_clip_source", "joint_recipe_source", "joint_recipe_shift")
ENVIRONMENTS = {"source": ["source"], "shift": ["source", "state_OR", "state_WA"]}
TESTS = ("state_CO", "state_UT")
OUTPUT = ROOT / "reports" / "configuration_selection" / "constraint_sensitivity.json"


def allowed(policy: str, frame: pd.DataFrame, protocol: dict) -> tuple[list[str], str]:
    ids = frame.drop_duplicates("candidate_id")
    if policy.startswith("epsilon_"):
        keep = ids[(ids.recipe == protocol["fixed_recipe"]) & (ids.clip_norm == protocol["fixed_clip"])]
    elif policy.startswith("joint_clip_"):
        keep = ids[ids.recipe == protocol["fixed_recipe"]]
    else:
        keep = ids
    return list(keep.candidate_id), policy.rsplit("_", 1)[1]


def cases(run: str, tau: float, floor: float, use_bounds: bool) -> pd.DataFrame:
    """One row per seed and policy: selected candidate and external outcome."""
    folder = ROOT / "reports" / "configuration_selection" / run
    protocol = json.loads((folder / "protocol.json").read_text())
    metrics = pd.read_csv(folder / "metrics.csv")
    rows = []
    for seed, seed_rows in metrics.groupby("seed"):
        validation = seed_rows[seed_rows.partition == "validation"]
        test = seed_rows[seed_rows.partition == "test"].set_index(["candidate_id", "environment"])
        for policy in POLICIES:
            candidates, rule = allowed(policy, validation, protocol)
            chosen = select_configuration(validation, ENVIRONMENTS[rule], tau=tau, floor=floor,
                                          cap=CAP, use_bounds=use_bounds, allowed=candidates)
            row = {"seed": int(seed), "policy": policy, "candidate": chosen,
                   "selected": chosen is not None,
                   "successful": False, "gap_slack": np.nan, "floor_slack": np.nan}
            if chosen is not None:
                ext = test.loc[[(chosen, env) for env in TESTS]]
                gap_slack = float((tau - ext.gap).min())
                floor_slack = float((ext.auc - floor).min())
                row.update(successful=gap_slack >= 0 and floor_slack >= 0,
                           gap_slack=gap_slack, floor_slack=floor_slack)
            rows.append(row)
    return pd.DataFrame(rows)


def check_frozen() -> None:
    """At the frozen constraints the re-analysis must equal the committed cases."""
    for run in RUNS.values():
        committed = pd.read_csv(ROOT / "reports" / "configuration_selection" / run / "cases.csv")
        for use_bounds in (False, True):
            ours = cases(run, FROZEN_TAU, FROZEN_FLOOR, use_bounds).set_index(["seed", "policy"])
            theirs = committed[(committed.uncertainty_bounds == use_bounds) & (committed.safety_margin == 0)
                               & committed.policy.isin(POLICIES)].set_index(["seed", "policy"])
            joined = ours.join(theirs[["selected", "successful"]].add_suffix("_committed"), how="inner")
            if len(joined) != len(ours) or not (
                (joined.selected == joined.selected_committed).all()
                and (joined.successful == joined.successful_committed).all()
            ):
                raise AssertionError(f"re-analysis does not reproduce committed {run} cases")


def summarise() -> dict:
    check_frozen()
    grid = []
    for representation, run in RUNS.items():
        for use_bounds in (False, True):
            for tau in TAUS:
                for floor in FLOORS:
                    table = cases(run, tau, floor, use_bounds)
                    for policy, part in table.groupby("policy"):
                        grid.append({"representation": representation, "bounds": use_bounds,
                                     "tau": tau, "floor": floor, "policy": policy,
                                     "selected": int(part.selected.sum()),
                                     "successful": int(part.successful.sum()), "cases": len(part)})
    slack = []
    for representation, run in RUNS.items():
        table = cases(run, FROZEN_TAU, FROZEN_FLOOR, True)
        for policy in ("joint_recipe_source", "joint_recipe_shift"):
            part = table[(table.policy == policy) & table.selected]
            slack.append({"representation": representation, "policy": policy, "selected": len(part),
                          "gap_slack_min": float(part.gap_slack.min()),
                          "gap_slack_median": float(part.gap_slack.median()),
                          "floor_slack_min": float(part.floor_slack.min()),
                          "floor_slack_median": float(part.floor_slack.median())})
    tight = []
    for representation, run in RUNS.items():
        for use_bounds in (True, False):
            table = cases(run, 0.02, FROZEN_FLOOR, use_bounds)
            wide = table.pivot(index="seed", columns="policy", values="successful").astype(int)
            source = table[table.policy == "joint_recipe_source"]
            shift = table[(table.policy == "joint_recipe_shift") & table.selected]
            contrast = exact_paired_yield(wide.joint_recipe_shift.to_numpy(),
                                          wide.joint_recipe_source.to_numpy())
            tight.append({"representation": representation, "bounds": use_bounds, "tau": 0.02,
                          "source_selected_failures": int((source.selected & ~source.successful).sum()),
                          "shift_selected_eps2": int(shift.candidate.str.endswith(":E2").sum()),
                          **{k: contrast[k] for k in ("discordant_wins", "discordant_losses",
                                                      "difference", "ci95_lower", "ci95_upper")}})
    return {"status": "post hoc; frozen-constraint cases reproduced exactly",
            "frozen": {"tau": FROZEN_TAU, "floor": FROZEN_FLOOR},
            "grid": grid, "external_slack_bounded_margin0": slack,
            "shift_minus_source_at_tau_0.02": tight}


if __name__ == "__main__":
    result = summarise()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(OUTPUT.relative_to(ROOT))
