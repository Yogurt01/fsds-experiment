"""E4 -- saturation decomposition of D's (1 - P) gate. Committed data only, no inference.

Tests H3 of docs/synthesis/rq2_research_synthesis.md section 6: the gate's failure at LLM
scale is structural, not a tuning problem. ex6 showed the symptom (Qwen3-4B: 88.1% of D
exactly zero, Tier-1 AUC 0.600 against D' at 0.997). This script supplies the mechanism,
per solver, on the five committed SciQ runs (four KDA_small encoders + Qwen3-4B):

    D  = (1 - P) * S * max(F, 0)          D' = S * max(F, 0)          so  D = (1 - P) * D'

  1. ZERO PARTITION. Every item with D == 0 is attributed to exactly one cause:
         f_side     D' == 0 and (1 - P) > 0     max(F,0) or S is zero; the gate is innocent
         gate_only  D' >  0 and (1 - P) == 0    the solver's prior alone erased the item
         both       D' == 0 and (1 - P) == 0
         underflow  D' >  0 and (1 - P) >  0    the product rounded to zero
     and again at the effective level: an item is gate-suppressed when D' > 0 and
     (1 - P) < EPSILON, i.e. the gate removes more than (1 - EPSILON) of its D' signal.

  2. MASS IDENTITY. sum(D) / sum(D') equals the D'-weighted mean of (1 - P) -- an algebraic
     identity, checked numerically to IDENTITY_TOL. The gate's attenuation is therefore a
     deterministic function of zero-context confidence and nothing else.

  3. TIE BLOCK. Items whose P is float-saturated (P == 1.0 exactly) share one value of P, so
     ANY function g(P) is constant across them: g(1) = 0 erases them, g(1) > 0 leaves them
     ranked exactly as D' ranks them. No threshold or reparameterisation of P can separate
     items inside that block. Its size is the structural ceiling on what a P-gate can do.

  4. TIER-1 AUC, D vs D' per solver (context_dependent vs prior_dependent, per-solver class),
     all eligible and within both_correct; plus the (1 - P)^gamma family as a supplement.
     These AUCs inherit ex6 section 14's circularity (F contains MarginC); they are used here
     only to measure how much ranking the gate REMOVES relative to D', never to rank metrics.

Pre-registered decision (fixed in this header before the first run):

    H3 SUPPORTED iff
      (i)   the mass identity holds on every solver, and
      (ii)  the solver with the highest Setting-A accuracy has a gate-attributable share of
            effective zeros >= SATURATED_SHARE_MIN, and
      (iii) Spearman(Setting-A accuracy, gate-attributable share) across solvers
            >= TRACKING_RHO_MIN.
    Otherwise NOT SUPPORTED, with the failing condition named.

Honest limit, carried into the report: five solver points, four of them clustered at
Setting-A accuracy 0.27-0.51. This is a mechanism with a two-cluster check, not a
dose-response curve.

Usage:
    python code/ex9_rq2_backlog/e4_saturation_decomposition.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex6_psfd_score.psfd import auc, spearman  # noqa: E402
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

DEFAULT_RUNS = (
    "results/ex6_psfd_score/psfd_scores_sciq_test_full.json",
    "results/ex6_psfd_score/psfd_scores_qwen3_4b_sciq.json",
)
DEFAULT_OUT = "results/ex9_rq2_backlog/e4_saturation_decomposition.json"

# --- fixed before the first run -------------------------------------------------------
EPSILON = 0.01                       # primary effective-zero threshold; ex6's own cut
EPSILON_SENSITIVITY = (1e-3, 0.05)   # reported alongside, never used for the decision
IDENTITY_TOL = 1e-9
SATURATED_SHARE_MIN = 0.90
TRACKING_RHO_MIN = 0.80
GAMMAS = (1.0, 0.5, 0.25, 0.1)       # supplementary (1 - P)^gamma family

SETTING_A_CORRECT = ("both_correct", "correct_to_wrong")


def _load(path: str) -> Dict:
    with open(resolve_path(path), encoding="utf-8") as handle:
        return json.load(handle)


def _auc_by_class(cells: Sequence[Dict], values: Sequence[float]) -> Dict:
    pos = [v for c, v in zip(cells, values) if c["counterfactual_class"] == "context_dependent"]
    neg = [v for c, v in zip(cells, values) if c["counterfactual_class"] == "prior_dependent"]
    return {"auc": auc(pos, neg), "n_positive": len(pos), "n_negative": len(neg)}


def _effective_partition(cells: Sequence[Dict], epsilon: float) -> Dict:
    gate = sum(1 for c in cells if c["D_prime"] > 0 and 1.0 - c["P"] < epsilon)
    f_side = sum(1 for c in cells if c["D_prime"] == 0)
    total = gate + f_side
    return {
        "epsilon": epsilon,
        "gate_suppressed": gate,
        "f_side_zero": f_side,
        "effective_zero": total,
        "frac_effective_zero": total / len(cells),
        "gate_attributable_share": gate / total if total else None,
    }


def decompose_solver(name: str, cells: Sequence[Dict]) -> Dict:
    n = len(cells)
    one_minus_p = [1.0 - c["P"] for c in cells]
    d = [c["D"] for c in cells]
    d_prime = [c["D_prime"] for c in cells]

    # 1. exact-zero partition
    exact = {"f_side": 0, "gate_only": 0, "both": 0, "underflow": 0}
    for c, g in zip(cells, one_minus_p):
        if c["D"] != 0.0:
            continue
        if c["D_prime"] == 0.0 and g == 0.0:
            exact["both"] += 1
        elif c["D_prime"] == 0.0:
            exact["f_side"] += 1
        elif g == 0.0:
            exact["gate_only"] += 1
        else:
            exact["underflow"] += 1
    n_zero = sum(exact.values())
    n_d_prime_zero = sum(1 for v in d_prime if v == 0.0)

    # 2. mass identity: sum(D)/sum(D') == D'-weighted mean of (1 - P)
    sum_d, sum_dp = sum(d), sum(d_prime)
    ratio = sum_d / sum_dp if sum_dp else None
    weighted = (sum(g * v for g, v in zip(one_minus_p, d_prime)) / sum_dp) if sum_dp else None
    # D is stored as (1-P)*S*max(F,0); check the per-item factorisation too.
    max_item_residual = max(abs(v - g * vp) for v, g, vp in zip(d, one_minus_p, d_prime))

    # 3. tie block at float saturation
    saturated = [c for c in cells if c["P"] == 1.0]
    both_correct = [c for c in cells if c["baseline_category"] == "both_correct"]
    saturated_bc = [c for c in both_correct if c["P"] == 1.0]

    # 4. Tier-1 AUCs (circular; used only as gate-removal measures)
    tier1 = {
        "all_eligible": {
            "D": _auc_by_class(cells, d),
            "D_prime": _auc_by_class(cells, d_prime),
            "one_minus_P": _auc_by_class(cells, one_minus_p),
        },
        "within_both_correct": {
            "D": _auc_by_class(both_correct, [c["D"] for c in both_correct]),
            "D_prime": _auc_by_class(both_correct, [c["D_prime"] for c in both_correct]),
            "one_minus_P": _auc_by_class(both_correct, [1.0 - c["P"] for c in both_correct]),
        },
        "gamma_family_all_eligible": {
            str(gamma): _auc_by_class(
                cells, [(g ** gamma) * vp for g, vp in zip(one_minus_p, d_prime)]
            )["auc"]
            for gamma in GAMMAS
        },
    }

    return {
        "solver": name,
        "n_eligible": n,
        "setting_A_accuracy": sum(
            1 for c in cells if c["baseline_category"] in SETTING_A_CORRECT
        ) / n,
        "mean_P": sum(c["P"] for c in cells) / n,
        "mean_one_minus_P": sum(one_minus_p) / n,
        "mean_D": sum_d / n,
        "mean_D_prime": sum_dp / n,
        "frac_one_minus_P_lt": {
            str(eps): sum(1 for g in one_minus_p if g < eps) / n
            for eps in (EPSILON,) + EPSILON_SENSITIVITY
        },
        "exact_zeros": {
            "n_D_zero": n_zero,
            "frac_D_zero": n_zero / n,
            "n_D_prime_zero": n_d_prime_zero,
            "frac_D_prime_zero": n_d_prime_zero / n,
            "partition": exact,
            "gate_attributable_share": (
                (exact["gate_only"] + exact["underflow"]) / n_zero if n_zero else None
            ),
        },
        "effective_zeros": _effective_partition(cells, EPSILON),
        "effective_zeros_sensitivity": [
            _effective_partition(cells, eps) for eps in EPSILON_SENSITIVITY
        ],
        "mass_identity": {
            "sum_D_over_sum_D_prime": ratio,
            "D_prime_weighted_mean_one_minus_P": weighted,
            "abs_difference": abs(ratio - weighted) if ratio is not None else None,
            "max_item_residual_D_minus_gate_times_D_prime": max_item_residual,
            "holds": (
                ratio is not None
                and abs(ratio - weighted) <= IDENTITY_TOL
                and max_item_residual <= IDENTITY_TOL
            ),
            "gate_removed_mass_share": (1.0 - ratio) if ratio is not None else None,
        },
        "tie_block": {
            "n_P_exactly_1": len(saturated),
            "frac_P_exactly_1": len(saturated) / n,
            "n_distinct_P": len({c["P"] for c in cells}),
            "n_both_correct": len(both_correct),
            "n_both_correct_P_exactly_1": len(saturated_bc),
            "frac_both_correct_P_exactly_1": (
                len(saturated_bc) / len(both_correct) if both_correct else None
            ),
            "note": "Any gate g(P) is constant on this block, so it cannot rank items in it.",
        },
        "tier1_auc_circular": tier1,
    }


def decide(rows: List[Dict]) -> Dict:
    identity_ok = all(r["mass_identity"]["holds"] for r in rows)
    top = max(rows, key=lambda r: r["setting_A_accuracy"])
    top_share = top["effective_zeros"]["gate_attributable_share"]
    shares = [r["effective_zeros"]["gate_attributable_share"] or 0.0 for r in rows]
    rho = spearman([r["setting_A_accuracy"] for r in rows], shares)
    checks = {
        "i_mass_identity_all_solvers": identity_ok,
        "ii_saturated_solver": top["solver"],
        "ii_saturated_solver_share": top_share,
        "ii_pass": top_share is not None and top_share >= SATURATED_SHARE_MIN,
        "iii_spearman_accuracy_vs_share": rho,
        "iii_pass": rho is not None and rho >= TRACKING_RHO_MIN,
    }
    failing = [k for k in ("i_mass_identity_all_solvers", "ii_pass", "iii_pass") if not checks[k]]
    return {
        "rule": (
            f"H3 SUPPORTED iff mass identity holds on every solver, the highest Setting-A "
            f"solver's gate share of effective zeros (eps={EPSILON}) >= {SATURATED_SHARE_MIN}, "
            f"and Spearman(Setting-A accuracy, share) >= {TRACKING_RHO_MIN}."
        ),
        "checks": checks,
        "verdict": "H3 SUPPORTED" if not failing else "H3 NOT SUPPORTED",
        "failing_conditions": failing,
        "limit": (
            "Five solver points; four encoders cluster at Setting-A accuracy 0.27-0.51. "
            "Read as a mechanism with a two-cluster check, not a dose-response curve."
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    rows: List[Dict] = []
    sources = []
    for path in args.runs:
        payload = _load(path)
        sources.append({"path": path, "tag": payload["tag"], "n_eligible": payload["n_eligible"]})
        for name in payload["solvers"]:
            cells = [item["per_solver"][name] for item in payload["items"]]
            assert len(cells) == payload["n_eligible"], (name, len(cells))
            row = decompose_solver(name, cells)
            # Cross-check against the committed census where one exists.
            census = payload.get("pair_census", {}).get(name, {})
            if "one_minus_P_lt_0.01" in census:
                assert census["one_minus_P_lt_0.01"] == round(
                    row["frac_one_minus_P_lt"][str(EPSILON)] * row["n_eligible"]
                ), (name, census)
            rows.append(row)

    rows.sort(key=lambda r: r["setting_A_accuracy"])
    report = {
        "what": "E4 saturation decomposition of D's (1 - P) gate (rq2_research_synthesis s7).",
        "sources": sources,
        "constants": {
            "EPSILON": EPSILON,
            "EPSILON_SENSITIVITY": list(EPSILON_SENSITIVITY),
            "IDENTITY_TOL": IDENTITY_TOL,
            "SATURATED_SHARE_MIN": SATURATED_SHARE_MIN,
            "TRACKING_RHO_MIN": TRACKING_RHO_MIN,
            "GAMMAS": list(GAMMAS),
        },
        "per_solver": rows,
        "decision": decide(rows),
    }

    out = ensure_parent(resolve_path(args.out))
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)

    def pct(v: Optional[float]) -> str:
        return "  n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:6.1%}"

    print(f"{'solver':34s} {'A-acc':>6s} {'1-P<.01':>7s} {'D=0':>6s} {'D`=0':>6s} "
          f"{'gate%0':>6s} {'effgate':>7s} {'massrm':>6s} {'AUC D':>6s} {'AUC D`':>6s} {'P==1':>6s}")
    for r in rows:
        t1 = r["tier1_auc_circular"]["all_eligible"]
        print(
            f"{r['solver'].split('/')[-1]:34s} {pct(r['setting_A_accuracy'])} "
            f"{pct(r['frac_one_minus_P_lt'][str(EPSILON)])} {pct(r['exact_zeros']['frac_D_zero'])} "
            f"{pct(r['exact_zeros']['frac_D_prime_zero'])} "
            f"{pct(r['exact_zeros']['gate_attributable_share'])} "
            f"{pct(r['effective_zeros']['gate_attributable_share'])} "
            f"{pct(r['mass_identity']['gate_removed_mass_share'])} "
            f"{t1['D']['auc']:6.3f} {t1['D_prime']['auc']:6.3f} "
            f"{pct(r['tie_block']['frac_P_exactly_1'])}"
        )
    print(json.dumps(report["decision"], indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
