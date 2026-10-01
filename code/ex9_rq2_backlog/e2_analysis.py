"""E2 -- score the AI-free annotator's Q2 sheet against the pre-registered gate.

Pre-registration: docs/ex9_rq2_backlog/e2_preregistration.md. Reads the returned E2 Q2 sheet
(and, if given, the Q1 sheet), the ex8 annotator 1 / 2 sheets for the overlap blocks, the E2
manifest for the IPW cells, and the committed ex2 run to turn a letter into gold / target.

    GATE  (i)  negatives >= NEG_MIN: items the E2 annotator reads as stating the GOLD option,
               counted unweighted on the E2 Q2 sheet
          (ii) Q2 kappa (five labels a-d/none, the ex8 convention) on the overlap block
               >= KAPPA_GATE against annotator 1 AND against annotator 2
          PASSED iff both. E3 is run only on PASSED.

    Reported without decision weight: binary reads-gold kappa on the overlap block; reads-gold
    rate per flag class (the rescan's precision on strict items, and its miss rate on
    unflagged ones -- a direct estimate of leaks no lexical matcher sees, H4); the IPW
    population reads-gold rate over the 860 items with a cell-stratified bootstrap CI; and,
    with --q1, the new annotator's Q1 kappa against annotators 1 and 2 on the Q1 overlap block.

Usage:
    python code/ex9_rq2_backlog/e2_analysis.py --q2 <filled e2_q2_sheet.csv> [--q1 <filled e2_q1_sheet.csv>]
    python code/ex9_rq2_backlog/e2_analysis.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.compare_metrics import analyse_q2, read_q2  # noqa: E402
from ex8_independent_labels.kappa_independent_labels import (  # noqa: E402
    KAPPA_GATE, _kappa, score_q1, score_q2,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

E2_DIR = "results/ex9_rq2_backlog/e2"
MANIFEST = f"{E2_DIR}/e2_manifest.json"
SHEETS_LOCK = f"{E2_DIR}/e2_sheets.LOCK.json"
EX2_RUN = "results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"
ANN1_Q2 = "results/ex8_independent_labels/q2_context_following_sheet.annotator1.csv"
ANN2_Q2 = "results/ex8_independent_labels/q2_context_following_sheet.annotator2.csv"
ANN1_Q1 = "results/ex8_independent_labels/q1_answerability_sheet.annotator1.csv"
ANN2_Q1 = "results/ex8_independent_labels/q1_answerability_sheet.annotator2.csv"
DEFAULT_OUT = "results/ex9_rq2_backlog/e2_analysis.json"

NEG_MIN = 20
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260928


def _sha(path: str) -> str:
    with open(resolve_path(path), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _wilson(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 6), round(c + h, 6)]


def ipw_rate(verdicts: Dict[int, str], cell_of: Dict[int, str], populations: Dict[str, int],
             event: str = "gold") -> Optional[float]:
    """Horvitz-Thompson share of the population whose passage reads as `event`."""
    by_cell: Dict[str, List[str]] = {}
    for item_id, verdict in verdicts.items():
        by_cell.setdefault(cell_of[item_id], []).append(verdict)
    covered = {c: v for c, v in by_cell.items() if v}
    if not covered:
        return None
    total = sum(populations[c] for c in covered)
    return sum(populations[c] * sum(1 for x in v if x == event) / len(v)
               for c, v in covered.items()) / total


def scored_verdicts(answers: Dict[int, str], records_path: str) -> Dict[int, str]:
    """ex8's letter -> verdict mapping, plus amendment 1 (2026-09-29, before scoring).

    A few SciQ items repeat an option string (item 418: a and d are both "microbe"). A letter
    whose option TEXT equals the target's or the gold's text is scored as that verdict, so the
    choice between identical options cannot decide the label. No other item is affected.
    """
    verdicts = analyse_q2(answers, records_path)["per_item"]
    with open(resolve_path(records_path), encoding="utf-8") as handle:
        records = {r["id"]: r for r in json.load(handle)["results"]}
    norm = lambda text: " ".join(text.lower().split())
    for item_id, answer in answers.items():
        if answer == "none" or verdicts[item_id] != "other_option":
            continue
        record = records[item_id]
        chosen = norm(record["options"]["abcd".index(answer)])
        if chosen == norm(record["options"][record["counterfactual_target_idx"]]):
            verdicts[item_id] = "target"
        elif chosen == norm(record["options"][record["answer_idx"]]):
            verdicts[item_id] = "gold"
    return verdicts


def analyse(q2_path: str, manifest: Dict, records_path: str, ann1: str, ann2: str,
            q1_path: Optional[str] = None, ann1_q1: str = ANN1_Q1, ann2_q1: str = ANN2_Q1) -> Dict:
    answers = read_q2(q2_path)
    verdicts = scored_verdicts(answers, records_path)
    overlap = manifest["q2"]["blocks"]["O"]
    cell_of = {int(k): v for k, v in manifest["ipw"]["cell_of"].items()}
    populations = manifest["ipw"]["populations"]

    k1 = score_q2(q2_path, ann1, overlap)
    k2 = score_q2(q2_path, ann2, overlap)

    def binary(other: str) -> Optional[Dict]:
        theirs = scored_verdicts(read_q2(other), records_path)
        pairs = [("gold" if verdicts[i] == "gold" else "not_gold",
                  "gold" if theirs[i] == "gold" else "not_gold")
                 for i in overlap if i in verdicts and i in theirs]
        return _kappa(pairs, ("gold", "not_gold"))

    negatives = sorted(i for i, v in verdicts.items() if v == "gold")
    by_flag: Dict[str, Dict] = {}
    for item_id, verdict in verdicts.items():
        flag = cell_of[item_id].split("|")[0]
        cell = by_flag.setdefault(flag, {"n": 0, "reads_gold": 0, "reads_target": 0})
        cell["n"] += 1
        cell["reads_gold"] += int(verdict == "gold")
        cell["reads_target"] += int(verdict == "target")
    for cell in by_flag.values():
        cell["reads_gold_rate"] = cell["reads_gold"] / cell["n"]
        cell["reads_gold_wilson95"] = _wilson(cell["reads_gold"], cell["n"])

    point = ipw_rate(verdicts, cell_of, populations)
    rng = random.Random(BOOTSTRAP_SEED)
    by_cell: Dict[str, List[int]] = {}
    for item_id in verdicts:
        by_cell.setdefault(cell_of[item_id], []).append(item_id)
    draws = []
    for _ in range(N_BOOTSTRAP):
        resampled = {}
        for ids in by_cell.values():
            for n, pick in enumerate(rng.choice(ids) for _ in ids):
                resampled[(pick, n)] = verdicts[pick]
        cells = {key: cell_of[key[0]] for key in resampled}
        value = ipw_rate(resampled, cells, populations)
        if value is not None:
            draws.append(value)
    draws.sort()

    k1v = (k1["unweighted"] or {}).get("kappa")
    k2v = (k2["unweighted"] or {}).get("kappa")
    checks = {
        "i_negatives": len(negatives),
        "i_pass": len(negatives) >= NEG_MIN,
        "ii_kappa_vs_annotator1": k1v,
        "ii_kappa_vs_annotator2": k2v,
        "ii_pass": k1v is not None and k2v is not None and k1v >= KAPPA_GATE and k2v >= KAPPA_GATE,
    }
    report = {
        "n_answered": len(answers),
        "verdict_counts": {v: sum(1 for x in verdicts.values() if x == v)
                           for v in ("target", "gold", "other_option", "none")},
        "negatives_ids": negatives,
        "reliability_overlap": {"n_block": len(overlap), "vs_annotator1": k1, "vs_annotator2": k2,
                                "binary_reads_gold_vs_annotator1": binary(ann1),
                                "binary_reads_gold_vs_annotator2": binary(ann2)},
        "reads_gold_by_flag_class": dict(sorted(by_flag.items())),
        "ipw_population_reads_gold": {
            "point": point,
            "cell_stratified_bootstrap95": ([draws[int(0.025 * len(draws))],
                                             draws[min(int(0.975 * len(draws)), len(draws) - 1)]]
                                            if draws else None),
            "cells_covered": sorted(by_cell),
            "note": "Population = cells with at least one label; an uncovered cell is excluded, "
                    "never imputed.",
        },
        "gate": {
            "rule": f"PASSED iff reads-gold negatives >= {NEG_MIN} (unweighted) and Q2 kappa on the "
                    f"overlap block >= {KAPPA_GATE} against annotator 1 and against annotator 2",
            "checks": checks,
            "verdict": "PASSED" if checks["i_pass"] and checks["ii_pass"] else "FAILED",
        },
    }
    if q1_path:
        o1 = manifest["q1"]["blocks"]["O1"]
        report["q1_calibration_overlap"] = {
            "vs_annotator1": score_q1(q1_path, ann1_q1, o1, role="e2_calibration"),
            "vs_annotator2": score_q1(q1_path, ann2_q1, o1, role="e2_calibration"),
            "note": "Supplementary. No gate: the ex8 Q1 gate already passed; this measures how "
                    "the new rater's Q1 labels mix with annotator 1's inside E3.",
        }
    return report


# ---------------------------------------------------------------------------------------
# Self-test: synthetic filled sheets, no real labels
# ---------------------------------------------------------------------------------------


def _write_filled(path: str, answers: Dict[int, str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("# synthetic\n")
        writer = csv.DictWriter(handle, fieldnames=["item_id", "stated_answer", "notes"])
        writer.writeheader()
        for item_id, answer in answers.items():
            writer.writerow({"item_id": item_id, "stated_answer": answer, "notes": ""})


def self_test() -> int:
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(resolve_path(EX2_RUN), encoding="utf-8") as handle:
        records = {r["id"]: r for r in json.load(handle)["results"]}
    letters = "abcd"
    q2_ids = [i for block in manifest["q2"]["blocks"].values() for i in block]
    overlap = manifest["q2"]["blocks"]["O"]
    ann1 = read_q2(ANN1_Q2)

    def sheet(n_gold: int, agree: bool) -> Dict[int, str]:
        out = {}
        gold_ids = set(sorted(q2_ids)[:n_gold])
        for i in q2_ids:
            r = records[i]
            idx = r["answer_idx"] if i in gold_ids else r["counterfactual_target_idx"]
            out[i] = letters[idx]
        for i in overlap:
            out[i] = ann1[i] if agree else letters[(letters.index(ann1[i]) + 1) % 4]
        return out

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, n_gold, agree, expected in (
            ("pass: 25 negatives, agrees", 25, True, "PASSED"),
            ("fail: too few negatives", 0, True, "FAILED"),
            ("fail: disagrees on overlap", 30, False, "FAILED"),
        ):
            path = os.path.join(tmp, "q2.csv")
            _write_filled(path, sheet(n_gold, agree))
            rep = analyse(path, manifest, EX2_RUN, ANN1_Q2, ANN2_Q2)
            got = rep["gate"]["verdict"]
            passed = got == expected
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'}  {name:30s} -> {got}  "
                  f"neg={rep['gate']['checks']['i_negatives']} "
                  f"k1={rep['gate']['checks']['ii_kappa_vs_annotator1']} "
                  f"ipw={rep['ipw_population_reads_gold']['point']}")
        # IPW sanity: everyone reads target except all strict items -> population rate 30/860.
        answers = {}
        for i in q2_ids:
            r = records[i]
            strict = manifest["ipw"]["cell_of"][str(i)].startswith("strict")
            answers[i] = letters[r["answer_idx"] if strict else r["counterfactual_target_idx"]]
        path = os.path.join(tmp, "q2.csv")
        _write_filled(path, answers)
        rep = analyse(path, manifest, EX2_RUN, ANN1_Q2, ANN2_Q2)
        covered = rep["ipw_population_reads_gold"]["cells_covered"]
        pop = sum(manifest["ipw"]["populations"][c] for c in covered)
        strict_pop = sum(manifest["ipw"]["populations"][c] for c in covered if c.startswith("strict"))
        expect = strict_pop / pop
        got = rep["ipw_population_reads_gold"]["point"]
        passed = abs(got - expect) < 1e-12
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  IPW recovers strict share {got:.4f} == {expect:.4f}")
    # Amendment 1: on item 418 (a and d both "microbe", target = a), d scores as target.
    dup = scored_verdicts({418: "d", 0: "d"}, EX2_RUN)
    plain = analyse_q2({418: "d"}, EX2_RUN)["per_item"]
    passed = dup[418] == "target" and plain[418] == "other_option" and dup[0] == analyse_q2(
        {0: "d"}, EX2_RUN)["per_item"][0]
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  amendment 1: 418 'd' -> {dup[418]} "
          f"(unamended {plain[418]}); item 0 unaffected")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--q2")
    parser.add_argument("--q1")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.q2:
        parser.error("--q2 is required")

    with open(resolve_path(SHEETS_LOCK), encoding="utf-8") as handle:
        lock = json.load(handle)
    assert _sha(MANIFEST) == lock["e2_manifest.json"], "E2 manifest changed since issue"
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    report = analyse(args.q2, manifest, EX2_RUN, ANN1_Q2, ANN2_Q2, args.q1)
    report["inputs"] = {"q2": args.q2, "q1": args.q1, "manifest_sha256": lock["e2_manifest.json"]}
    with open(ensure_parent(resolve_path(args.out)), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps(report["gate"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
