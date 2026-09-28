"""E1 -- re-score the repair / neutral / control arms and apply the pre-registered decision.

Pre-registration: docs/ex9_rq2_backlog/e1_preregistration.md, hash-locked together with this
file, repair_residuals.py and the arms file in results/ex9_rq2_backlog/e1_prereg.LOCK.json.
This script refuses to run if any locked hash has changed.

Scoring reuses ex2's own code path unchanged: `score_three_settings` (one encoder resident at a
time, the same truncation and choice-probability code as the committed run) and `build_record`
(the same classification). Only the Setting-C passage differs between variants:

    C  the committed counterfactual passage, re-scored here -- the BASELINE, so every
       comparison is made within one numeric environment
    R  repaired        N  neutral-deletion          (controls: R is byte-identical to C)

Settings A and B are re-scored too and compared with the committed probabilities, as a check
that this run reproduces ex2.

Primary analysis (pair level = one item x one solver):
    base      pairs whose re-scored C class is prior_dependent, on the primary flagged items
    R_change  share of base pairs whose R class is not prior_dependent
    control   for each control set, |prior_dependent rate under R - under C| (pp)

    H1 SUPPORTED iff R_change >= 0.50 and every control set moves <= 5 pp.
    Otherwise H1 REJECTED, reason named.
    Mechanism (read only if H1 is supported): N_change >= 0.50 -> gold removal;
    N_change < 0.25 -> target dose; otherwise mixed.

Usage:
    python code/ex9_rq2_backlog/run_e1_rescore.py --self-test          # synthetic, no models
    python code/ex9_rq2_backlog/run_e1_rescore.py --limit 3            # smoke run
    python code/ex9_rq2_backlog/run_e1_rescore.py                      # full run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

ARMS = "results/ex9_rq2_backlog/e1_arms.json"
LOCK = "results/ex9_rq2_backlog/e1_prereg.LOCK.json"
EX2_RUN = "results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"
DEFAULT_OUT = "results/ex9_rq2_backlog/e1_rescore.json"
DEFAULT_LOG = "results/ex9_rq2_backlog/e1_rescore.log"

# --- pre-registered constants -----------------------------------------------------------
R_CHANGE_MIN = 0.50
CONTROL_MOVE_MAX = 0.05
N_GOLD_REMOVAL_MIN = 0.50
N_TARGET_DOSE_MAX = 0.25
REPRO_TOL = 1e-4
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260928
SPURIOUS_IDS = (40, 57)  # ex7 adjudication SPURIOUS among the primary items; sensitivity only

CLASSES = ("context_dependent", "prior_dependent", "unstable_other")
PD = "prior_dependent"
ENSEMBLE = "ENSEMBLE"

logger = logging.getLogger("e1_rescore")


# ---------------------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------------------


def sha256(path: str) -> str:
    with open(resolve_path(path), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def verify_lock(lock_path: str) -> Dict:
    with open(resolve_path(lock_path), encoding="utf-8") as handle:
        lock = json.load(handle)
    bad = {p: h for p, h in lock["files"].items() if sha256(p) != h}
    if bad:
        raise SystemExit(f"LOCK MISMATCH -- refusing to run: {sorted(bad)}")
    return lock


# ---------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 6), round(centre + half, 6)]


def cluster_bootstrap(pairs: Sequence[Dict], stat, seed: int = BOOTSTRAP_SEED) -> Optional[List[float]]:
    """Percentile CI resampling ITEMS (pairs within an item share a passage)."""
    by_item: Dict[int, List[Dict]] = {}
    for pair in pairs:
        by_item.setdefault(pair["id"], []).append(pair)
    ids = sorted(by_item)
    if not ids:
        return None
    rng = random.Random(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        sample = [p for i in (rng.choice(ids) for _ in ids) for p in by_item[i]]
        value = stat(sample)
        if value is not None:
            draws.append(value)
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[min(int(0.975 * len(draws)), len(draws) - 1)]]


def _rate(pairs: Sequence[Dict], key: str) -> Optional[float]:
    return sum(1 for p in pairs if p[key]) / len(pairs) if pairs else None


# ---------------------------------------------------------------------------------------
# Analysis (pure: rows in, report out)
# ---------------------------------------------------------------------------------------


def pair_rows(rows: Sequence[Dict], solvers: Sequence[str]) -> List[Dict]:
    """One row per (item, solver or ENSEMBLE) with its class under each variant."""
    by_key: Dict[tuple, Dict] = {}
    for row in rows:
        for solver in list(solvers) + [ENSEMBLE]:
            cell = row["ensemble"] if solver == ENSEMBLE else row["per_model"][solver]
            key = (row["id"], row["group"], solver)
            entry = by_key.setdefault(key, {"id": row["id"], "group": row["group"],
                                            "solver": solver, "cls": {}, "p_gold": {}, "p_cf": {}})
            entry["cls"][row["variant"]] = cell["counterfactual_class"]
            entry["p_gold"][row["variant"]] = cell["p_correct_counterfactual_passage"]
            entry["p_cf"][row["variant"]] = cell["p_counterfactual_target_counterfactual_passage"]
    return list(by_key.values())


def _transitions(pairs: Sequence[Dict], variant: str) -> Dict[str, Dict[str, int]]:
    table = {a: {b: 0 for b in CLASSES} for a in CLASSES}
    for pair in pairs:
        if variant in pair["cls"]:
            table[pair["cls"]["C"]][pair["cls"][variant]] += 1
    return table


def _change_block(pairs: Sequence[Dict], variant: str) -> Dict:
    base = [p for p in pairs if p["cls"]["C"] == PD and variant in p["cls"]]
    marked = [{**p, "changed": p["cls"][variant] != PD} for p in base]
    k = sum(p["changed"] for p in marked)
    return {
        "n_base_pairs": len(base),
        "n_items": len({p["id"] for p in base}),
        "n_changed": k,
        "change_rate": k / len(base) if base else None,
        "wilson95": wilson(k, len(base)),
        "item_cluster_bootstrap95": cluster_bootstrap(marked, lambda s: _rate(s, "changed")),
        "to_context_dependent": sum(1 for p in base if p["cls"][variant] == "context_dependent"),
        "to_unstable_other": sum(1 for p in base if p["cls"][variant] == "unstable_other"),
    }


def _soft(pairs: Sequence[Dict], variant: str) -> Dict:
    use = [p for p in pairs if variant in p["cls"]]
    if not use:
        return {}
    return {
        "mean_delta_p_gold_C": sum(p["p_gold"][variant] - p["p_gold"]["C"] for p in use) / len(use),
        "mean_delta_p_cf_C": sum(p["p_cf"][variant] - p["p_cf"]["C"] for p in use) / len(use),
        "n_pairs": len(use),
    }


def _pd_rate(pairs: Sequence[Dict], variant: str) -> Dict:
    k = sum(1 for p in pairs if p["cls"][variant] == PD)
    return {"prior_dependent": k, "n": len(pairs),
            "rate": k / len(pairs) if pairs else None, "wilson95": wilson(k, len(pairs))}


def analyse(rows: Sequence[Dict], solvers: Sequence[str], primary_ids: Sequence[int],
            control_groups: Sequence[str]) -> Dict:
    pairs = pair_rows(rows, solvers)
    primary = set(primary_ids)
    solver_pairs = [p for p in pairs if p["solver"] != ENSEMBLE]
    flagged = [p for p in solver_pairs if p["group"] == "flagged" and p["id"] in primary]
    flagged_ens = [p for p in pairs if p["solver"] == ENSEMBLE and p["group"] == "flagged"
                   and p["id"] in primary]

    report: Dict = {
        "primary": {v: _change_block(flagged, v) for v in ("R", "N")},
        "transitions_pair_level": {v: _transitions(flagged, v) for v in ("R", "N")},
        "per_solver": {
            s: {v: _change_block([p for p in flagged if p["solver"] == s], v) for v in ("R", "N")}
            for s in solvers
        },
        "ensemble": {v: _change_block(flagged_ens, v) for v in ("R", "N")},
        "soft_all_flagged_pairs": {v: _soft(flagged, v) for v in ("R", "N")},
        "sensitivity_excluding_spurious": {
            v: _change_block([p for p in flagged if p["id"] not in SPURIOUS_IDS], v)
            for v in ("R", "N")
        },
    }

    controls = {}
    for group in control_groups:
        cp = [p for p in solver_pairs if p["group"] == group]
        before, after = _pd_rate(cp, "C"), _pd_rate(cp, "R")
        controls[group] = {
            "pd_rate_C": before,
            "pd_rate_R": after,
            "movement_pp": (abs(after["rate"] - before["rate"]) if cp else None),
            "n_pairs_any_class_change": sum(1 for p in cp if p["cls"]["R"] != p["cls"]["C"]),
        }
    report["controls"] = controls
    report["descriptive_O3_baseline_pd_rate"] = {
        "flagged": _pd_rate(flagged, "C"),
        **{g: controls[g]["pd_rate_C"] for g in control_groups},
    }
    report["decision"] = decide(report)
    return report


def decide(report: Dict) -> Dict:
    r = report["primary"]["R"]["change_rate"]
    n = report["primary"]["N"]["change_rate"]
    moves = {g: c["movement_pp"] for g, c in report["controls"].items()}
    reasons = []
    if r is None or r < R_CHANGE_MIN:
        reasons.append(f"R_change {r} < {R_CHANGE_MIN}")
    for group, move in moves.items():
        if move is None or move > CONTROL_MOVE_MAX:
            reasons.append(f"{group} moved {move} > {CONTROL_MOVE_MAX}")
    supported = not reasons
    mechanism = None
    if supported and n is not None:
        mechanism = ("gold_removal" if n >= N_GOLD_REMOVAL_MIN
                     else "target_dose" if n < N_TARGET_DOSE_MAX else "mixed")
    return {
        "R_change": r, "N_change": n, "control_movement": moves,
        "verdict": "H1 SUPPORTED" if supported else "H1 REJECTED",
        "reasons": reasons,
        "mechanism": mechanism,
        "rule": (f"H1 SUPPORTED iff R_change >= {R_CHANGE_MIN} and every control set moves "
                 f"<= {CONTROL_MOVE_MAX}. Mechanism if supported: N_change >= "
                 f"{N_GOLD_REMOVAL_MIN} gold_removal, < {N_TARGET_DOSE_MAX} target_dose, else mixed."),
    }


# ---------------------------------------------------------------------------------------
# Self-test on synthetic rows (no models)
# ---------------------------------------------------------------------------------------


def _fake_row(item_id: int, group: str, variant: str, solvers: Sequence[str], cls: str) -> Dict:
    cell = {"counterfactual_class": cls, "p_correct_counterfactual_passage": 0.5,
            "p_counterfactual_target_counterfactual_passage": 0.3}
    return {"id": item_id, "group": group, "variant": variant,
            "per_model": {s: dict(cell) for s in solvers}, "ensemble": dict(cell)}


def self_test() -> int:
    solvers = ["s1", "s2"]
    groups = ["control_dose", "control_extract"]

    def build(r_flip: int, n_flip: int, control_flip: int, n_items: int = 10) -> List[Dict]:
        rows = []
        for i in range(n_items):
            rows.append(_fake_row(i, "flagged", "C", solvers, PD))
            rows.append(_fake_row(i, "flagged", "R", solvers,
                                  "context_dependent" if i < r_flip else PD))
            rows.append(_fake_row(i, "flagged", "N", solvers,
                                  "unstable_other" if i < n_flip else PD))
            for g in groups:
                cid = 100 + i + (50 if g == groups[1] else 0)
                rows.append(_fake_row(cid, g, "C", solvers, PD if i < 3 else "context_dependent"))
                rows.append(_fake_row(cid, g, "R", solvers,
                                      "context_dependent" if i < control_flip else
                                      (PD if i < 3 else "context_dependent")))
        return rows

    cases = [
        ("supported, gold removal", build(8, 7, 0), "H1 SUPPORTED", "gold_removal"),
        ("supported, target dose", build(8, 1, 0), "H1 SUPPORTED", "target_dose"),
        ("supported, mixed", build(6, 3, 0), "H1 SUPPORTED", "mixed"),
        ("rejected, neither moves", build(2, 2, 0), "H1 REJECTED", None),
        ("rejected, controls move", build(8, 8, 2), "H1 REJECTED", None),
        ("boundary R = 0.50 passes", build(5, 0, 0), "H1 SUPPORTED", "target_dose"),
    ]
    ok = True
    for name, rows, verdict, mechanism in cases:
        rep = analyse(rows, solvers, list(range(10)), groups)
        got = (rep["decision"]["verdict"], rep["decision"]["mechanism"])
        passed = got == (verdict, mechanism)
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name:28s} -> {got}  "
              f"R={rep['decision']['R_change']} N={rep['decision']['N_change']} "
              f"ctrl={rep['decision']['control_movement']}")
    # Transition table and cluster bootstrap sanity on one case.
    rep = analyse(build(8, 7, 0), solvers, list(range(10)), groups)
    assert rep["transitions_pair_level"]["R"][PD]["context_dependent"] == 16
    assert rep["primary"]["R"]["n_base_pairs"] == 20
    lo, hi = rep["primary"]["R"]["item_cluster_bootstrap95"]
    assert lo <= 0.8 <= hi, (lo, hi)
    print("PASS  transitions / cluster bootstrap sanity")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--arms", default=ARMS)
    parser.add_argument("--lock", default=LOCK)
    parser.add_argument("--run", default=EX2_RUN)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--log-file", default=DEFAULT_LOG)
    parser.add_argument("--limit", type=int, default=0,
                        help="Smoke run: first N arm items only; writes <out>.smoke.json.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    lock = verify_lock(args.lock)

    import torch  # deferred: the self-test needs no torch

    from ex2_counterfactual import run_counterfactual_experiment as ex2
    from ex1_reproduce_KDA.kda_tiny import KDA_SMALL

    out_path = resolve_path(args.out)
    log_path = resolve_path(args.log_file)
    if args.limit:
        out_path = out_path.replace(".json", ".smoke.json")
        log_path = log_path.replace(".log", ".smoke.log")
    ex2.setup_logging(ensure_parent(log_path), verbose=False, append=False)

    with open(resolve_path(args.arms), encoding="utf-8") as handle:
        arms = json.load(handle)
    with open(resolve_path(args.run), encoding="utf-8") as handle:
        committed = {r["id"]: r for r in json.load(handle)["results"]}

    items = arms["items"][: args.limit] if args.limit else arms["items"]
    solvers = list(KDA_SMALL)
    assert sorted(solvers) == sorted(committed[items[0]["id"]]["per_model"]), "solver set drifted"

    samples, meta = [], []
    for item in items:
        variants = ("C", "R", "N") if item["group"] == "flagged" else ("C", "R")
        for variant in variants:
            record = committed[item["id"]]
            assert record["counterfactual_passage"] == item["passage_C"], item["id"]
            samples.append({**record, "counterfactual_passage": item[f"passage_{variant}"]})
            meta.append({"id": item["id"], "group": item["group"], "variant": variant})

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("E1 re-score: %d items, %d scored passages, %d solvers, device %s",
                len(items), len(samples), len(solvers), device)
    started = time.time()
    cache = ex2.score_three_settings(samples, solvers, device, max(1, len(samples) // 10))
    seconds = time.time() - started

    rows, repro = [], {"max_abs_diff": {"A": 0.0, "B": 0.0, "C": 0.0},
                       "class_disagreements_C": 0, "n_pairs_C": 0}
    key = {"A": "probabilities_no_passage", "B": "probabilities_original_passage",
           "C": "probabilities_counterfactual_passage"}
    for index, (sample, info) in enumerate(zip(samples, meta)):
        record = ex2.build_record(sample, {s: cache[s][index] for s in solvers}, solvers)
        rows.append({**info, "per_model": record["per_model"], "ensemble": record["ensemble"]})
        base = committed[info["id"]]
        for s in solvers:
            for setting in ("A", "B") + (("C",) if info["variant"] == "C" else ()):
                diff = max(abs(a - b) for a, b in zip(cache[s][index][setting],
                                                      base["per_model"][s][key[setting]]))
                repro["max_abs_diff"][setting] = max(repro["max_abs_diff"][setting], diff)
            if info["variant"] == "C":
                repro["n_pairs_C"] += 1
                repro["class_disagreements_C"] += int(
                    record["per_model"][s]["counterfactual_class"]
                    != base["per_model"][s]["counterfactual_class"])
    repro["within_tolerance"] = all(v <= REPRO_TOL for v in repro["max_abs_diff"].values())

    control_groups = sorted({i["group"] for i in items if i["group"] != "flagged"})
    report = analyse(rows, solvers, arms["primary_flagged_ids"], control_groups)
    payload = {
        "what": "E1 repair-and-re-run (docs/ex9_rq2_backlog/e1_preregistration.md).",
        "lock": {"path": args.lock, "verified": True, "fixed": lock.get("fixed")},
        "smoke_limit": args.limit or None,
        "device": device,
        "torch": torch.__version__,
        "scoring_seconds": seconds,
        "solvers": solvers,
        "reproduction_vs_committed_ex2": repro,
        "analysis": report,
        "rows": rows,
    }
    with open(ensure_parent(out_path), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)

    d = report["decision"]
    logger.info("reproduction: %s", json.dumps(repro))
    logger.info("R_change %s  N_change %s  controls %s", d["R_change"], d["N_change"],
                d["control_movement"])
    logger.info("VERDICT %s  mechanism %s  %s", d["verdict"], d["mechanism"], d["reasons"])
    logger.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
