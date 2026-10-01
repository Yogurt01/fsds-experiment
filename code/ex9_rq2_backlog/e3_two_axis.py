"""E3 -- two-axis (P, F) rule versus the scalar candidates, on the joint human label.

Pre-registration: docs/ex9_rq2_backlog/e3_preregistration.md. Tests H2 (dependency is two-
dimensional). Runs only after E2's gate has PASSED; refuses otherwise.

Joint label (the first label in the project that is neither Setting-C-derived nor a proxy for a
term inside one candidate):

    positive  Q1 DEPENDENT (rating 1-2: an unaided student would not answer it)
              AND Q2 reads the counterfactual TARGET (the passage licenses the edited answer)
    negative  every other item carrying both labels

Label sources, fixed: ex8 annotator 1 wherever ex8 labelled the item, the E2 annotator
otherwise. Sensitivity S1 swaps in annotator 2 for annotator 1. Sensitivity S2 drops the
flagged_strict items, where a failed substitution is a common cause of a gold reading AND of
F near 0.

Candidates, read as committed (ex6 ensemble over the four encoders, nothing re-fit):

    TWO       min(r(1 - P), r(F)) + 1e-6 * r(F)   r = average rank over all 860 eligible items,
                                                  fixed before any label; ties go to F
    KDA_cont, F, D, D_prime                       the scalars

Primary statistic: IPW AUC over the E2 cells (flag class x ex8 stratum), weight = cell
population / items in the cell carrying both labels. Unweighted AUC reported alongside.

    best     = the scalar with the highest IPW AUC (point estimate)
    diff     = AUC(TWO) - AUC(best); paired, cell-stratified bootstrap 95% CI, best held fixed
    SUPPORTED     diff >= 0.05 and CI lower bound > 0
    INCONCLUSIVE  diff >= 0.05 and CI lower bound <= 0
    REJECTED      diff < 0.05   (RQ2 has a scalar answer; the combination-rule search resumes,
                                 now against a non-circular instrument)
    NOT_EVALUABLE fewer than MIN_CLASS positives or negatives

Usage:
    python code/ex9_rq2_backlog/e3_two_axis.py --e2-q2 <filled> --e2-q1 <filled>
    python code/ex9_rq2_backlog/e3_two_axis.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.compare_metrics import (  # noqa: E402
    auc, average_ranks, load_metrics, read_q1, read_q2,
)
from ex9_rq2_backlog.e2_analysis import scored_verdicts  # noqa: E402  (amendment 1)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

MANIFEST = "results/ex9_rq2_backlog/e2/e2_manifest.json"
E2_REPORT = "results/ex9_rq2_backlog/e2_analysis.json"
EX2_RUN = "results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"
EX6_SCORES = "results/ex6_psfd_score/psfd_scores_sciq_test_full.json"
ANN = {
    1: ("results/ex8_independent_labels/q1_answerability_sheet.annotator1.csv",
        "results/ex8_independent_labels/q2_context_following_sheet.annotator1.csv"),
    2: ("results/ex8_independent_labels/q1_answerability_sheet.annotator2.csv",
        "results/ex8_independent_labels/q2_context_following_sheet.annotator2.csv"),
}
DEFAULT_OUT = "results/ex9_rq2_backlog/e3_two_axis.json"

SCALARS = ("KDA_cont", "F", "D", "D_prime")
MARGIN = 0.05
MIN_CLASS = 10
TIE_EPS = 1e-6
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260928


def candidate_scores(scores_path: str = EX6_SCORES) -> Dict[int, Dict[str, float]]:
    """All five candidates per item. Ranks are over the 860-item population, label-free."""
    with open(resolve_path(scores_path), encoding="utf-8") as handle:
        items = json.load(handle)["items"]
    metrics = load_metrics(scores_path)
    ids = [it["id"] for it in items]
    one_minus_p = [1.0 - it["ensemble"]["all"]["P_mean"] for it in items]
    f = [it["ensemble"]["all"]["F_mean"] for it in items]
    n = len(ids)
    r_p = [r / n for r in average_ranks(one_minus_p)]
    r_f = [r / n for r in average_ranks(f)]
    for i, rp, rf in zip(ids, r_p, r_f):
        metrics[i]["TWO"] = min(rp, rf) + TIE_EPS * rf
    return metrics


def joint_labels(q1: Dict[int, int], q2_verdict: Dict[int, str]) -> Dict[int, int]:
    return {i: int(q1[i] <= 2 and q2_verdict[i] == "target") for i in q1 if i in q2_verdict}


def _weights(labels: Dict[int, int], cell_of: Dict[int, str],
             populations: Dict[str, int]) -> Dict[int, float]:
    counts: Dict[str, int] = {}
    for i in labels:
        counts[cell_of[i]] = counts.get(cell_of[i], 0) + 1
    return {i: populations[cell_of[i]] / counts[cell_of[i]] for i in labels}


def _auc_for(ids: Sequence[int], labels: Dict[int, int], metric: str,
             scores: Dict[int, Dict[str, float]], weights: Optional[Dict[int, float]]) -> Optional[float]:
    pos = [i for i in ids if labels[i] == 1]
    neg = [i for i in ids if labels[i] == 0]
    if weights is None:
        return auc([scores[i][metric] for i in pos], [scores[i][metric] for i in neg])
    return auc([scores[i][metric] for i in pos], [scores[i][metric] for i in neg],
               [weights[i] for i in pos], [weights[i] for i in neg])


def evaluate(labels: Dict[int, int], scores: Dict[int, Dict[str, float]], cell_of: Dict[int, str],
             populations: Dict[str, int], n_bootstrap: int = N_BOOTSTRAP) -> Dict:
    ids = sorted(labels)
    n_pos = sum(labels.values())
    n_neg = len(ids) - n_pos
    weights = _weights(labels, cell_of, populations)
    aucs = {m: {"ipw": _auc_for(ids, labels, m, scores, weights),
                "unweighted": _auc_for(ids, labels, m, scores, None)}
            for m in ("TWO",) + SCALARS}
    out: Dict = {"n": len(ids), "n_positive": n_pos, "n_negative": n_neg, "auc": aucs}
    if n_pos < MIN_CLASS or n_neg < MIN_CLASS:
        out["decision"] = {"verdict": "NOT_EVALUABLE",
                           "reason": f"class sizes {n_pos}/{n_neg} below {MIN_CLASS}"}
        return out

    best = max(SCALARS, key=lambda m: aucs[m]["ipw"])
    diff = aucs["TWO"]["ipw"] - aucs[best]["ipw"]

    by_cell: Dict[str, List[int]] = {}
    for i in ids:
        by_cell.setdefault(cell_of[i], []).append(i)
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(n_bootstrap):
        picks = [rng.choice(members) for members in by_cell.values() for _ in members]
        # Duplicate draws are distinct units; weights follow the original cell sizes.
        pos = [i for i in picks if labels[i] == 1]
        neg = [i for i in picks if labels[i] == 0]
        if not pos or not neg:
            continue
        two = auc([scores[i]["TWO"] for i in pos], [scores[i]["TWO"] for i in neg],
                  [weights[i] for i in pos], [weights[i] for i in neg])
        ref = auc([scores[i][best] for i in pos], [scores[i][best] for i in neg],
                  [weights[i] for i in pos], [weights[i] for i in neg])
        draws.append(two - ref)
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(int(0.975 * len(draws)), len(draws) - 1)]

    if diff < MARGIN:
        verdict = "REJECTED"
    elif lo > 0:
        verdict = "SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
    out["decision"] = {
        "best_scalar": best,
        "diff_ipw": diff,
        "diff_bootstrap95": [lo, hi],
        "verdict": verdict,
        "rule": f"SUPPORTED iff AUC(TWO) - AUC(best scalar) >= {MARGIN} (IPW) and the paired "
                f"bootstrap lower bound > 0; >= {MARGIN} with lower bound <= 0 is INCONCLUSIVE; "
                f"< {MARGIN} is REJECTED.",
    }
    return out


def assemble(e2_q1: str, e2_q2: str, primary_annotator: int, records_path: str = EX2_RUN):
    """Q1 ratings and Q2 verdicts per item: ex8 annotator where ex8 labelled it, else E2."""
    q1_ex8, _ = read_q1(ANN[primary_annotator][0])
    q2_ex8 = scored_verdicts(read_q2(ANN[primary_annotator][1]), records_path)
    q1_e2, _ = read_q1(e2_q1)
    q2_e2 = scored_verdicts(read_q2(e2_q2), records_path)
    q1 = {**q1_e2, **q1_ex8}
    q2 = {**q2_e2, **q2_ex8}
    source = {i: ("ex8" if i in q1_ex8 else "e2", "ex8" if i in q2_ex8 else "e2")
              for i in set(q1) & set(q2)}
    return q1, q2, source


def run(e2_q1: str, e2_q2: str, manifest: Dict, scores: Dict, n_bootstrap: int = N_BOOTSTRAP) -> Dict:
    cell_of = {int(k): v for k, v in manifest["ipw"]["cell_of"].items()}
    populations = manifest["ipw"]["populations"]
    report: Dict = {}
    for name, annotator, drop_strict in (("primary", 1, False),
                                         ("S1_annotator2", 2, False),
                                         ("S2_excluding_strict", 1, True)):
        q1, q2, source = assemble(e2_q1, e2_q2, annotator)
        labels = joint_labels(q1, q2)
        if drop_strict:
            labels = {i: v for i, v in labels.items() if not cell_of[i].startswith("strict")}
        block = evaluate(labels, scores, cell_of, populations, n_bootstrap)
        block["label_sources"] = {
            f"q1_{a}_q2_{b}": sum(1 for i in labels if source[i] == (a, b))
            for a in ("ex8", "e2") for b in ("ex8", "e2")
        }
        report[name] = block
    report["verdict"] = report["primary"]["decision"]["verdict"]
    return report


# ---------------------------------------------------------------------------------------
# Self-test: synthetic joint labels, no annotator labels touched
# ---------------------------------------------------------------------------------------


def self_test() -> int:
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    cell_of = {int(k): v for k, v in manifest["ipw"]["cell_of"].items()}
    populations = manifest["ipw"]["populations"]
    scores = candidate_scores()
    with open(resolve_path("results/ex8_independent_labels/annotation_manifest.json"),
              encoding="utf-8") as handle:
        ex8_ids = {int(k) for k in json.load(handle)["stratum_membership"]}
    ids = sorted({i for b in manifest["q2"]["blocks"].values() for i in b} | ex8_ids)
    median = lambda m: sorted(scores[i][m] for i in ids)[len(ids) // 2]
    two_cut, f_cut = sorted(scores[i]["TWO"] for i in ids)[int(0.7 * len(ids))], median("F")
    rng = random.Random(1)

    cases: List[tuple] = [
        ("label = TWO's own ordering", lambda i: int(scores[i]["TWO"] > two_cut), "SUPPORTED"),
        ("label = F above median", lambda i: int(scores[i]["F"] > f_cut), "REJECTED"),
        ("tiny positive class", lambda i: int(i in ids[:5]), "NOT_EVALUABLE"),
    ]
    ok = True
    for name, rule, expected in cases:
        labels = {i: rule(i) for i in ids}
        got = evaluate(labels, scores, cell_of, populations, n_bootstrap=300)
        verdict = got["decision"]["verdict"]
        passed = verdict == expected
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name:28s} -> {verdict}  "
              f"{ {k: round(v['ipw'], 3) for k, v in got['auc'].items() if v['ipw'] is not None} }")
    # Weighted AUC equals unweighted when every weight is 1.
    labels = {i: rng.randint(0, 1) for i in ids}
    flat_pop = {c: sum(1 for i in labels if cell_of[i] == c) for c in populations}
    got = evaluate(labels, scores, cell_of, {**populations, **flat_pop}, n_bootstrap=10)
    same = all(abs(v["ipw"] - v["unweighted"]) < 1e-12 for v in got["auc"].values())
    ok &= same
    print(f"{'PASS' if same else 'FAIL'}  IPW AUC == unweighted AUC under unit weights")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--e2-q1")
    parser.add_argument("--e2-q2")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not (args.e2_q1 and args.e2_q2):
        parser.error("--e2-q1 and --e2-q2 are required")

    with open(resolve_path(E2_REPORT), encoding="utf-8") as handle:
        gate = json.load(handle)["gate"]["verdict"]
    if gate != "PASSED":
        raise SystemExit(f"E2 gate is {gate}; E3 is not run (pre-registration section 1).")
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    report = run(args.e2_q1, args.e2_q2, manifest, candidate_scores())
    report["inputs"] = {"e2_q1": args.e2_q1, "e2_q2": args.e2_q2, "e2_gate": gate}
    with open(ensure_parent(resolve_path(args.out)), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: v["decision"] for k, v in report.items() if isinstance(v, dict)
                      and "decision" in v}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
