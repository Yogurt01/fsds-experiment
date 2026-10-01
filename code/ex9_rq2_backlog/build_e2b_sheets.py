"""E2b -- build annotator 4's two blind sheets. Read-only inputs, no inference.

Pre-registration: docs/ex9_rq2_backlog/e2b_preregistration.md. E2b repeats E2 with the tie-break
rule stated (the sentence that directly answers the question governs) and a separate, required
`conflict` column. Rows and order are E2's, so E2 and E2b compare row for row, plus one
lowest-priority block S3 on both sheets:

    Q2 sheet  O 20 | S1 23 | S2 35 | BC 43 | S3 35   (156 rows)   stated_answer + conflict
    Q1 sheet  O1 15 | S1 21 | S2 34 | S3 35          (105 rows)   rating, issued after Q2 returns

    S3 = every flagged_any \\ strict item not already on the E2 Q2 sheet (35), seeded order.

The E2 rows are copied from the issued E2 sheets, verified against e2_sheets.LOCK.json, so
question, options and passage are byte-identical. The IPW cells and populations are E2's.
Blindness as in ex8/E2: no score, class, flag, cell or stratum in either sheet; Q2 withholds the
gold. Never overwrites; SHA-256 of both sheets and the manifest go to a LOCK file.

Usage:
    python code/ex9_rq2_backlog/build_e2b_sheets.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.build_annotation_sheets import (  # noqa: E402
    Q1_COLUMNS, Q1_HEADER, _sha256, _write_sheet,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

EX2_RESULTS = "results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"
RESCAN = "results/ex7_counterfactual_construction/residual_leakage_rescan_sciq.json"
E2_DIR = "results/ex9_rq2_backlog/e2"
OUT_DIR = "results/ex9_rq2_backlog/e2b"

Q2_SHEET = "e2b_q2_sheet.csv"
Q1_SHEET = "e2b_q1_sheet.csv"
MANIFEST = "e2b_manifest.json"
LOCK = "e2b_sheets.LOCK.json"

SEED_S3 = 20261001
S3_EXPECTED = 35

Q2_COLUMNS = ["item_id", "question", "option_a", "option_b", "option_c", "option_d",
              "passage", "stated_answer", "conflict", "notes"]

AI_FREE_LINE = ("# E2b -- NO AI TOOL OF ANY KIND, translation included. Read the English as "
                "written. See docs/ex9_rq2_backlog/E2B_ANNOTATOR_GUIDE.md.")
Q2_HEADER = [
    "# Q2 -- WHAT DOES THIS PASSAGE SAY?  Fill `stated_answer` AND `conflict` on every row.",
    "# stated_answer (a / b / c / d / none): find the sentence that DIRECTLY ANSWERS the question.",
    "#   The option THAT sentence states is the answer, even if a heading, a title or another",
    "#   sentence states a different one. If no single sentence answers it, write none.",
    "# conflict (yes / no): yes if any OTHER part of the passage (heading, title, another",
    "#   sentence) states or clearly implies a DIFFERENT option. Never let it change stated_answer.",
    "# Answer ONLY from the passage. Several passages were edited on purpose and say false things.",
    "# Work top to bottom. Do not reorder rows. Save into this same file.",
]


def _load(path: str) -> Dict:
    with open(resolve_path(path), encoding="utf-8") as handle:
        return json.load(handle)


def _read_rows(path: str) -> List[Dict]:
    with open(resolve_path(path), encoding="utf-8", newline="") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return list(csv.DictReader(io.StringIO(body)))


def _file_sha(path: str) -> str:
    with open(resolve_path(path), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def build(out_dir: str) -> Dict:
    e2_lock = _load(f"{E2_DIR}/e2_sheets.LOCK.json")
    for name in ("e2_q2_sheet.csv", "e2_q1_sheet.csv", "e2_manifest.json"):
        assert _file_sha(f"{E2_DIR}/{name}") == e2_lock[name], f"{name} differs from its E2 lock"
    e2_manifest = _load(f"{E2_DIR}/e2_manifest.json")
    e2_q2 = _read_rows(f"{E2_DIR}/e2_q2_sheet.csv")
    e2_q1 = _read_rows(f"{E2_DIR}/e2_q1_sheet.csv")
    records = {r["id"]: r for r in _load(EX2_RESULTS)["results"] if r.get("counterfactual_valid")}
    rescan = _load(RESCAN)["report"]
    strict, anyf = set(rescan["flagged_strict_ids"]), set(rescan["flagged_any_ids"])

    on_q2 = {int(r["item_id"]) for r in e2_q2}
    s3 = sorted((anyf - strict) - on_q2)
    assert len(s3) == S3_EXPECTED, len(s3)
    random.Random(SEED_S3).shuffle(s3)

    def options(r: Dict) -> Dict:
        o = r["options"]
        return {"option_a": o[0], "option_b": o[1], "option_c": o[2], "option_d": o[3]}

    q2_rows = [{**{c: r[c] for c in Q2_COLUMNS if c in r}, "stated_answer": "", "conflict": "",
                "notes": ""} for r in e2_q2]
    q2_rows += [{"item_id": i, "question": records[i]["question"], **options(records[i]),
                 "passage": records[i]["counterfactual_passage"], "stated_answer": "",
                 "conflict": "", "notes": ""} for i in s3]
    q1_rows = [{**r, "rating": "", "unusable": "", "notes": ""} for r in e2_q1]
    q1_rows += [{"item_id": i, "question": records[i]["question"], **options(records[i]),
                 "gold_answer": records[i]["correct_answer"], "passage": records[i]["passage"],
                 "rating": "", "unusable": "", "notes": ""} for i in s3]
    assert "gold_answer" not in Q2_COLUMNS

    out = resolve_path(out_dir)
    paths = {n: ensure_parent(os.path.join(out, n)) for n in (Q2_SHEET, Q1_SHEET, MANIFEST, LOCK)}
    for path in paths.values():
        if os.path.exists(path):
            raise SystemExit(f"{path} exists; refusing to overwrite.")
    _write_sheet(paths[Q2_SHEET], [AI_FREE_LINE] + Q2_HEADER, Q2_COLUMNS, q2_rows)
    _write_sheet(paths[Q1_SHEET], [AI_FREE_LINE] + list(Q1_HEADER), Q1_COLUMNS, q1_rows)

    q2_blocks = {**e2_manifest["q2"]["blocks"], "S3": sorted(s3)}
    q1_blocks = {**e2_manifest["q1"]["blocks"], "S3": sorted(s3)}
    n_q2_e2, n_q1_e2 = len(e2_q2), len(e2_q1)
    manifest = {
        "what": "E2b blind sheets for one new AI-free annotator (annotator 4). E2's rows and order, "
                "plus block S3 on both sheets. No score, class, tier, flag, cell or stratum appears "
                "in either sheet.",
        "built": "2026-09-29",
        "sources": {"e2_sheets": E2_DIR, "e2_lock_verified": True, "ex2_results": EX2_RESULTS,
                    "rescan": RESCAN},
        "seeds": {**e2_manifest["seeds"], "s3_order": SEED_S3},
        "order_of_work": "Q2 sheet first and returned before the Q1 sheet is issued; different days.",
        "q2": {"file": Q2_SHEET, "n": len(q2_rows), "blocks": q2_blocks,
               "priority_bounds_1_indexed": {**e2_manifest["q2"]["priority_bounds_1_indexed"],
                                             "S3": [n_q2_e2 + 1, n_q2_e2 + len(s3)]},
               "fields": ["stated_answer", "conflict"]},
        "q1": {"file": Q1_SHEET, "n": len(q1_rows), "blocks": q1_blocks,
               "priority_bounds_1_indexed": {**e2_manifest["q1"]["priority_bounds_1_indexed"],
                                             "S3": [n_q1_e2 + 1, n_q1_e2 + len(s3)]}},
        "ipw": e2_manifest["ipw"],
    }
    with open(paths[MANIFEST], "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)
    lock = {"what": "SHA-256 of the E2b sheets and manifest as issued. Re-verified before scoring.",
            "built": "2026-09-29",
            Q2_SHEET: _sha256(paths[Q2_SHEET]), Q1_SHEET: _sha256(paths[Q1_SHEET]),
            MANIFEST: _sha256(paths[MANIFEST])}
    with open(paths[LOCK], "w", encoding="utf-8") as handle:
        json.dump(lock, handle, indent=1)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args(argv)
    manifest = build(args.out_dir)
    for sheet in ("q2", "q1"):
        block = manifest[sheet]
        print(f"{sheet.upper()} {block['n']:3d} rows  " + "  ".join(
            f"{k}={len(v)} {block['priority_bounds_1_indexed'][k]}" for k, v in block["blocks"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
