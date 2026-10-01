"""E2 option A -- annotator 3's reconciled relabelling of their own "two answers" rows. POST HOC.

The E2 gate FAILED on the canonical sheet (e2_gate_result.md), and that verdict is final. After a
debrief that clarified the tie-break rule, annotator 3 relabels -- themselves, with no AI and no
labels suggested by anyone -- the rows where their own note says the passage states two answers.
The result is a SEPARATE file and a SENSITIVITY analysis. It never replaces the canonical sheet,
never produces a gate verdict and never unblocks E3. Its kappa against annotators 1 and 2 is not
independent: the debrief was prompted by disagreement with exactly those raters.

Three steps, each refusing to overwrite:

    --build-worksheet   the rows whose note starts "two answers" (selected by annotator 3's own
                        notes, nothing else), with their original answer and note, and a blank
                        `reconciled_answer` column. Writes e2_q2_reconcile_worksheet.csv
    --merge <filled>    validates the returned worksheet and writes
                        e2_q2_sheet.annotator3.reconciled.csv: the canonical sheet with
                        `stated_answer` replaced ONLY on worksheet rows, `notes` untouched
    --analyse           scores the reconciled sheet with e2_analysis.analyse (unchanged) and
                        writes e2_analysis.reconciled_posthoc.json, with the gate block renamed
                        so it cannot be read as a gate

Usage:
    python code/ex9_rq2_backlog/e2_reconcile.py --build-worksheet
    python code/ex9_rq2_backlog/e2_reconcile.py --merge <filled worksheet>
    python code/ex9_rq2_backlog/e2_reconcile.py --analyse
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.build_annotation_sheets import Q2_COLUMNS, _write_sheet  # noqa: E402
from ex9_rq2_backlog.e2_analysis import (  # noqa: E402
    ANN1_Q2, ANN2_Q2, EX2_RUN, MANIFEST, analyse,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

E2_DIR = "results/ex9_rq2_backlog/e2"
CANONICAL = f"{E2_DIR}/e2_q2_sheet.annotator3.csv"
WORKSHEET = f"{E2_DIR}/e2_q2_reconcile_worksheet.csv"
RECONCILED = f"{E2_DIR}/e2_q2_sheet.annotator3.reconciled.csv"
POSTHOC_OUT = "results/ex9_rq2_backlog/e2_analysis.reconciled_posthoc.json"

VALID = {"a", "b", "c", "d", "none"}
WORKSHEET_COLUMNS = ["sheet_row", "item_id", "question", "option_a", "option_b", "option_c",
                     "option_d", "passage", "original_answer", "original_notes",
                     "reconciled_answer", "reconcile_notes"]
WORKSHEET_HEADER = [
    "# E2 RECONCILIATION WORKSHEET -- annotator 3 only. NO AI TOOL OF ANY KIND.",
    "# These are the rows where YOUR note says the passage states two answers. For each row,",
    "# fill `reconciled_answer` (a / b / c / d / none) using this rule, and nothing else:",
    "#   Find the sentence that directly answers the question. The option THAT sentence states",
    "#   is the answer, even if a heading, a title or a later sentence states a different one.",
    "#   If no single sentence directly answers the question, use `none`.",
    "# `reconciled_answer` MAY equal `original_answer`. Fill every row. Do not edit other columns.",
    "# `reconcile_notes` is optional free text.",
]
BANNER = ("POST-HOC SENSITIVITY ANALYSIS -- not a gate. The E2 gate verdict is FAILED on the "
          "canonical sheet and stands. Kappa here is not independent of annotators 1 and 2.")


def _sha(path: str) -> str:
    with open(resolve_path(path), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _read(path: str) -> List[Dict]:
    with open(resolve_path(path), encoding="utf-8", newline="") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return list(csv.DictReader(io.StringIO(body)))


def _refuse(path: str) -> None:
    if os.path.exists(resolve_path(path)):
        raise SystemExit(f"{path} exists; refusing to overwrite.")


def build_worksheet() -> None:
    _refuse(WORKSHEET)
    rows = []
    for n, r in enumerate(_read(CANONICAL), start=1):
        if r["notes"].strip().lower().startswith("two answers"):
            rows.append({"sheet_row": n, "item_id": r["item_id"], "question": r["question"],
                         **{f"option_{x}": r[f"option_{x}"] for x in "abcd"},
                         "passage": r["passage"], "original_answer": r["stated_answer"],
                         "original_notes": r["notes"], "reconciled_answer": "",
                         "reconcile_notes": ""})
    _write_sheet(ensure_parent(resolve_path(WORKSHEET)), WORKSHEET_HEADER, WORKSHEET_COLUMNS, rows)
    print(f"{len(rows)} rows -> {WORKSHEET}  sha256 {_sha(WORKSHEET)}")
    print(f"canonical sheet sha256 {_sha(CANONICAL)} (unchanged)")


def merge(filled: str) -> None:
    _refuse(RECONCILED)
    issued = {r["item_id"]: r for r in _read(WORKSHEET)}
    returned = _read(filled)
    assert [r["item_id"] for r in returned] == list(issued), "worksheet rows added, removed or reordered"
    frozen = [c for c in WORKSHEET_COLUMNS if c not in ("reconciled_answer", "reconcile_notes")]
    for r in returned:
        for c in frozen:
            assert r[c] == issued[r["item_id"]][c], (r["item_id"], c)
        assert r["reconciled_answer"].strip().lower() in VALID, (r["item_id"], r["reconciled_answer"])
    relabel = {r["item_id"]: r["reconciled_answer"].strip().lower() for r in returned}

    with open(resolve_path(CANONICAL), encoding="utf-8", newline="") as handle:
        raw = handle.read()
    header = [line for line in raw.splitlines() if line.startswith("#")]
    rows = _read(CANONICAL)
    out = [{**r, "stated_answer": relabel.get(r["item_id"], r["stated_answer"])} for r in rows]
    _write_sheet(ensure_parent(resolve_path(RECONCILED)), header, Q2_COLUMNS, out)
    changed = [(r["item_id"], r["stated_answer"], relabel[r["item_id"]])
               for r in rows if r["item_id"] in relabel and relabel[r["item_id"]] != r["stated_answer"]]
    print(f"{len(relabel)} worksheet rows, {len(changed)} changed -> {RECONCILED}")
    print(f"sha256: worksheet(filled) {_sha(filled)}  reconciled {_sha(RECONCILED)}  "
          f"canonical {_sha(CANONICAL)} (unchanged)")


def analyse_posthoc() -> None:
    _refuse(POSTHOC_OUT)
    with open(resolve_path(MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    report = analyse(RECONCILED, manifest, EX2_RUN, ANN1_Q2, ANN2_Q2)
    report["post_hoc_thresholds_not_a_gate"] = report.pop("gate")
    report["post_hoc_thresholds_not_a_gate"]["pattern"] = (
        report["post_hoc_thresholds_not_a_gate"].pop("verdict"))
    report = {"banner": BANNER, "canonical_gate_verdict": "FAILED",
              "inputs": {"reconciled": RECONCILED, "sha256": _sha(RECONCILED)}, **report}
    with open(ensure_parent(resolve_path(POSTHOC_OUT)), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(BANNER)
    print(json.dumps(report["post_hoc_thresholds_not_a_gate"], indent=1))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build-worksheet", action="store_true")
    group.add_argument("--merge", metavar="FILLED_WORKSHEET")
    group.add_argument("--analyse", action="store_true")
    args = parser.parse_args(argv)
    if args.build_worksheet:
        build_worksheet()
    elif args.merge:
        merge(args.merge)
    else:
        analyse_posthoc()
    return 0


if __name__ == "__main__":
    sys.exit(main())
