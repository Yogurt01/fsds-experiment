"""E2b -- score annotator 4's sheets against the pre-registered gate (E2's thresholds, unchanged).

Pre-registration: docs/ex9_rq2_backlog/e2b_preregistration.md.

    GATE      e2_analysis.analyse, unchanged, on the E2b manifest: reads-gold negatives >= 20
              (unweighted) and Q2 kappa >= 0.70 on block O against annotator 1 AND annotator 2.
              `stated_answer` only; `conflict` never enters the gate. PASSED -> E3 unblocked.

    Secondary, no decision weight:
      conflict      rate of conflict = yes by flag class (Wilson), and blank/invalid counts
      e2_vs_e2b     on the 121 rows both sheets share: annotator 3 (canonical, E2) verdict x
                    annotator 4 verdict, and annotator 3's "two answers" note x annotator 4's
                    conflict flag. Descriptive only.

Usage:
    python code/ex9_rq2_backlog/e2b_analysis.py --q2 <filled e2b_q2_sheet> [--q1 <filled e2b_q1_sheet>]
    python code/ex9_rq2_backlog/e2b_analysis.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.compare_metrics import read_q2  # noqa: E402
from ex9_rq2_backlog.e2_analysis import (  # noqa: E402
    ANN1_Q2, ANN2_Q2, EX2_RUN, _wilson, analyse, scored_verdicts,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

E2B_DIR = "results/ex9_rq2_backlog/e2b"
MANIFEST = f"{E2B_DIR}/e2b_manifest.json"
SHEETS_LOCK = f"{E2B_DIR}/e2b_sheets.LOCK.json"
A3_CANONICAL = "results/ex9_rq2_backlog/e2/e2_q2_sheet.annotator3.csv"
DEFAULT_OUT = "results/ex9_rq2_backlog/e2b_analysis.json"
CONFLICT_VALUES = {"yes": "yes", "y": "yes", "no": "no", "n": "no"}


def _rows(path: str) -> List[Dict]:
    with open(resolve_path(path), encoding="utf-8", newline="") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return list(csv.DictReader(io.StringIO(body)))


def conflict_table(q2_path: str, cell_of: Dict[int, str]) -> Dict:
    by_flag: Dict[str, Dict] = {}
    invalid, blank = [], []
    flags: Dict[int, str] = {}
    for row in _rows(q2_path):
        item_id = int(row["item_id"])
        raw = row.get("conflict", "").strip().lower()
        if not raw:
            blank.append(item_id)
            continue
        value = CONFLICT_VALUES.get(raw)
        if value is None:
            invalid.append(item_id)
            continue
        flags[item_id] = value
        cell = by_flag.setdefault(cell_of[item_id].split("|")[0], {"n": 0, "conflict_yes": 0})
        cell["n"] += 1
        cell["conflict_yes"] += int(value == "yes")
    for cell in by_flag.values():
        cell["rate"] = cell["conflict_yes"] / cell["n"]
        cell["wilson95"] = _wilson(cell["conflict_yes"], cell["n"])
    return {"by_flag_class": dict(sorted(by_flag.items())), "blank_ids": blank,
            "invalid_ids": invalid, "flags": flags}


def e2_vs_e2b(verdicts4: Dict[int, str], flags4: Dict[int, str]) -> Dict:
    verdicts3 = scored_verdicts(read_q2(A3_CANONICAL), EX2_RUN)
    notes3 = {int(r["item_id"]): r["notes"].strip().lower().startswith("two answers")
              for r in _rows(A3_CANONICAL)}
    shared = sorted(set(verdicts3) & set(verdicts4))
    labels = ("target", "gold", "other_option", "none")
    verdict_x = {f"a3_{a}__a4_{b}": sum(1 for i in shared if verdicts3[i] == a and verdicts4[i] == b)
                 for a in labels for b in labels}
    conflict_x = {f"a3_two_answers_{a}__a4_conflict_{b}": sum(
        1 for i in shared if i in flags4 and notes3[i] == a and flags4[i] == b)
        for a in (True, False) for b in ("yes", "no")}
    return {"n_shared": len(shared), "verdict_crosstab": verdict_x, "conflict_crosstab": conflict_x,
            "note": "Descriptive only. Annotator 3's labels are the canonical E2 labels."}


def run(q2_path: str, manifest: Dict, q1_path: Optional[str] = None) -> Dict:
    report = analyse(q2_path, manifest, EX2_RUN, ANN1_Q2, ANN2_Q2, q1_path)
    cell_of = {int(k): v for k, v in manifest["ipw"]["cell_of"].items()}
    conflicts = conflict_table(q2_path, cell_of)
    verdicts4 = scored_verdicts(read_q2(q2_path), EX2_RUN)
    report["conflict"] = {k: v for k, v in conflicts.items() if k != "flags"}
    report["e2_vs_e2b"] = e2_vs_e2b(verdicts4, conflicts["flags"])
    report["e3_unblocked"] = report["gate"]["verdict"] == "PASSED"
    return report


def self_test() -> int:
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(resolve_path(EX2_RUN), encoding="utf-8") as handle:
        records = {r["id"]: r for r in json.load(handle)["results"]}
    ids = [i for block in manifest["q2"]["blocks"].values() for i in block]
    ann1 = read_q2(ANN1_Q2)
    strict = [i for i in ids if manifest["ipw"]["cell_of"][str(i)].startswith("strict")]
    letters = "abcd"
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, gold_ids, expected in (
            ("pass: all strict read gold", set(strict), "PASSED"),
            ("fail: only the 5 overlap golds", {i for i in manifest["q2"]["blocks"]["O"]
                                                if ann1.get(i) and letters.index(ann1[i]) ==
                                                records[i]["answer_idx"]}, "FAILED"),
        ):
            path = os.path.join(tmp, "q2.csv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("# synthetic\n")
                writer = csv.DictWriter(handle, fieldnames=["item_id", "stated_answer", "conflict", "notes"])
                writer.writeheader()
                for i in ids:
                    r = records[i]
                    idx = r["answer_idx"] if i in gold_ids else r["counterfactual_target_idx"]
                    if i in manifest["q2"]["blocks"]["O"]:
                        idx = letters.index(ann1[i])
                    writer.writerow({"item_id": i, "stated_answer": letters[idx],
                                     "conflict": "yes" if i in strict else "no", "notes": ""})
            rep = run(path, manifest)
            got = rep["gate"]["verdict"]
            strict_yes = rep["conflict"]["by_flag_class"]["strict"]
            passed = (got == expected and rep["e3_unblocked"] == (expected == "PASSED")
                      and strict_yes["conflict_yes"] == strict_yes["n"] == 30
                      and not rep["conflict"]["blank_ids"])
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'}  {name:34s} -> {got}  "
                  f"neg={rep['gate']['checks']['i_negatives']} "
                  f"k1={rep['gate']['checks']['ii_kappa_vs_annotator1']} "
                  f"conflict strict {strict_yes['conflict_yes']}/{strict_yes['n']} "
                  f"shared={rep['e2_vs_e2b']['n_shared']}")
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
    with open(resolve_path(MANIFEST), "rb") as handle:
        assert hashlib.sha256(handle.read()).hexdigest() == lock["e2b_manifest.json"], \
            "E2b manifest changed since issue"
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    report = run(args.q2, manifest, args.q1)
    report["inputs"] = {"q2": args.q2, "q1": args.q1}
    with open(ensure_parent(resolve_path(args.out)), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({"gate": report["gate"], "e3_unblocked": report["e3_unblocked"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
