"""E3-EXPLORATORY -- NOT the pre-registered E3. Run after E2's gate FAILED (2026-09-29).

The pre-registered E3 (e3_two_axis.py) is not run: its precondition, the E2 gate, failed. This
script reuses E3's candidates, joint label and statistics UNCHANGED (it imports them) on the
labels that exist today, without Annotator 3's Q1 sheet. Nothing it outputs changes the status of
H2 or O4. Configurations and the reading rule are declared here, before the first run:

    X2  PRIMARY-EXPLORATORY   the 100 ex8 Q1 items. Q1: annotator 1. Q2: annotator 1 on stratum A
                              (55), annotator 3 on strata B/C (45). IPW over the E2 cells
    X3  sensitivity           X2, with annotator 3's conflict-noted B/C items scored not-target
    X4  sensitivity           X2, with annotator 2's Q1 and Q2 in place of annotator 1's
    X5  sensitivity           X2, excluding flagged_strict items (the F common cause)
    X1  descriptive only      stratum A alone, annotator 1 (n = 55, 10 positives). Stratum A was
                              selected on extremes of F and KDA_cont, so its AUCs for those two
                              are distorted; reported, never read

Reading rule (fixed now): the pattern label printed is E3's own rule applied mechanically
(TWO - best scalar >= 0.05 with bootstrap lower bound > 0, etc.), renamed `exploratory_pattern`
so it cannot be mistaken for a verdict. The asymmetric interpretation is also fixed now:
H2 and the TWO rule were formulated after seeing ex8's results on these same labels (D leads
on Q1, F leads on Q2), so a favourable pattern here is EXPECTED and confirms nothing; an
unfavourable one (TWO not ahead even on the data that suggested it) is informative.

Usage:
    python code/ex9_rq2_backlog/e3_exploratory.py --counts-only     # class sizes and ESS, no AUCs
    python code/ex9_rq2_backlog/e3_exploratory.py                   # full exploratory pass
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from typing import Dict, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.compare_metrics import read_q1, read_q2  # noqa: E402
from ex9_rq2_backlog.e2_analysis import EX2_RUN, scored_verdicts  # noqa: E402
from ex9_rq2_backlog.e3_two_axis import (  # noqa: E402
    ANN, MANIFEST, candidate_scores, evaluate, joint_labels, _weights,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

A3_Q2 = "results/ex9_rq2_backlog/e2/e2_q2_sheet.annotator3.csv"
EX8_MANIFEST = "results/ex8_independent_labels/annotation_manifest.json"
DEFAULT_OUT = "results/ex9_rq2_backlog/e3_exploratory.json"
BANNER = ("EXPLORATORY -- not the pre-registered E3 (E2 gate FAILED). Does not change the "
          "status of H2 or O4. Labels were already analysed in ex8, and H2 was formed on them.")


def _load(path: str) -> Dict:
    with open(resolve_path(path), encoding="utf-8") as handle:
        return json.load(handle)


def _a3_conflict_ids() -> set:
    with open(resolve_path(A3_Q2), encoding="utf-8", newline="") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return {int(r["item_id"]) for r in csv.DictReader(io.StringIO(body)) if r["notes"].strip()}


def configurations() -> Dict[str, Dict[int, int]]:
    strata = {int(k): v for k, v in _load(EX8_MANIFEST)["stratum_membership"].items()}
    a_ids = {i for i, s in strata.items() if s == "A"}
    bc_ids = {i for i, s in strata.items() if s != "A"}
    cell_of = {int(k): v for k, v in _load(MANIFEST)["ipw"]["cell_of"].items()}
    q1 = {a: read_q1(ANN[a][0])[0] for a in (1, 2)}
    q2 = {a: scored_verdicts(read_q2(ANN[a][1]), EX2_RUN) for a in (1, 2)}
    q2_a3 = scored_verdicts(read_q2(A3_Q2), EX2_RUN)
    conflict = _a3_conflict_ids()
    bc_a3 = {i: q2_a3[i] for i in bc_ids if i in q2_a3}

    x2 = joint_labels(q1[1], {**bc_a3, **q2[1]})
    x3 = joint_labels(q1[1], {**{i: ("conflict" if i in conflict else v)
                                 for i, v in bc_a3.items()}, **q2[1]})
    x4 = joint_labels(q1[2], {**bc_a3, **q2[2]})
    x5 = {i: v for i, v in x2.items() if not cell_of[i].startswith("strict")}
    x1 = joint_labels({i: r for i, r in q1[1].items() if i in a_ids}, q2[1])
    return {"X2_primary_exploratory": x2, "X3_conflict_not_target": x3,
            "X4_annotator2": x4, "X5_excluding_strict": x5, "X1_stratum_A_descriptive": x1}


def kish_ess(weights: Sequence[float]) -> float:
    return sum(weights) ** 2 / sum(w * w for w in weights)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--counts-only", action="store_true")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    manifest = _load(MANIFEST)
    cell_of = {int(k): v for k, v in manifest["ipw"]["cell_of"].items()}
    populations = manifest["ipw"]["populations"]
    configs = configurations()

    print(BANNER)
    report: Dict = {"banner": BANNER, "declared_in": "code/ex9_rq2_backlog/e3_exploratory.py docstring",
                    "configs": {}}
    for name, labels in configs.items():
        weights = _weights(labels, cell_of, populations)
        pos = sum(labels.values())
        line = (f"{name:28s} n={len(labels):3d} pos={pos:3d} neg={len(labels) - pos:3d} "
                f"Kish ESS={kish_ess(list(weights.values())):5.1f}")
        if args.counts_only:
            print(line)
            continue
        block = evaluate(labels, candidate_scores(), cell_of, populations)
        decision = block.pop("decision")
        decision["exploratory_pattern"] = decision.pop("verdict")
        block["exploratory_reading"] = decision
        block["kish_ess"] = kish_ess(list(weights.values()))
        report["configs"][name] = block
        aucs = "  ".join(f"{m} {v['ipw']:.3f}" for m, v in block["auc"].items() if v["ipw"] is not None)
        print(f"{line}\n    IPW AUC: {aucs}\n    pattern: {decision}")

    if not args.counts_only:
        with open(ensure_parent(resolve_path(args.out)), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
