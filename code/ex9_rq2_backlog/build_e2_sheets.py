"""E2 -- build the AI-free annotator's two blind sheets. Read-only inputs, no inference.

E2 (docs/ex9_rq2_backlog/e2_preregistration.md) enlarges Q2's negative class -- passages a
human reads as still stating the GOLD answer -- by over-sampling the rescan-flagged items, and
gives every ex8 Q1 item a Q2 label so E3 has a joint-label population. One new annotator, who
uses no AI tool of any kind, fills two sheets on two different days, Q2 FIRST: Q1 shows the
gold answer, which would contaminate a later Q2 reading of the same item.

Sheet 1 -- Q2, what does the counterfactual passage state? Rows in priority order:

    O   overlap     20  ex8 Q2 items: all 7 flagged_strict ones (incl. the 5 known gold
                        readings) + 13 drawn at random from the other 48. Double-rated with
                        ex8 annotators 1 and 2 -> the E2 reliability gate
    S1  strict      23  flagged_strict items not in ex8 Q2 -> the negative class
    S2  any         35  sampled from flagged_any \\ strict, not already on the sheet
    BC  ex8 Q1 B/C  43  the ex8 Q1 stratum-B/C items not already on the sheet -> E3's joint label

Sheet 2 -- Q1, answerability without the passage (issued only after Sheet 1 is returned):

    O1  overlap     15  drawn at random from the ex8 Q1 double block -> new annotator's Q1
                        calibration against annotators 1 and 2
    S1  strict      21  S1 items without an ex8 Q1 rating
    S2  any         34  S2 items without an ex8 Q1 rating -- lowest priority, droppable

Blindness follows ex8 exactly: the same columns and header text, no score, class, bucket, tier,
flag or stratum in either sheet; priority is encoded only in row order. Q2 withholds the gold.

IPW. The sample is deliberately enriched, so every population figure is reweighted over cells
(flag class x ex8 stratum) that partition the 860 CF-eligible items. Selection inside every cell
is either complete or a seeded random draw, so the labelled fraction of a cell is its inclusion
probability. The manifest records each item's cell and every cell's population; the analysis
computes fractions from what was actually labelled, so an early stop is reweighted correctly.

Never overwrites without --force. SHA-256 of both sheets and the manifest go to a LOCK file.

Usage:
    python code/ex9_rq2_backlog/build_e2_sheets.py
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
from typing import Dict, List, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.build_annotation_sheets import (  # noqa: E402
    Q1_COLUMNS, Q1_HEADER, Q2_COLUMNS, Q2_HEADER, _sha256, _write_sheet, stratify,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

EX2_RESULTS = "results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"
EX6_SCORES = "results/ex6_psfd_score/psfd_scores_sciq_test_full.json"
RESCAN = "results/ex7_counterfactual_construction/residual_leakage_rescan_sciq.json"
EX8_MANIFEST = "results/ex8_independent_labels/annotation_manifest.json"
EX8_Q2_SHEET = "results/ex8_independent_labels/q2_context_following_sheet.csv"
OUT_DIR = "results/ex9_rq2_backlog/e2"

Q2_SHEET = "e2_q2_sheet.csv"
Q1_SHEET = "e2_q1_sheet.csv"
MANIFEST = "e2_manifest.json"
LOCK = "e2_sheets.LOCK.json"

SEED_SAMPLE = 20260928
SEED_Q2 = 20260929
SEED_Q1 = 20260930

OVERLAP_Q2_OTHERS = 13
S2_SIZE = 35
OVERLAP_Q1 = 15

AI_FREE_LINE = ("# E2 -- NO AI TOOL OF ANY KIND, translation included. Read the English as written. "
                "See docs/ex9_rq2_backlog/E2_ANNOTATOR_GUIDE.md.")

FORBIDDEN = {"score", "stratum", "tier", "class", "bucket", "flag", "cell",
             "kda", "F", "D", "P", "S"}


def _load(path: str) -> Dict:
    with open(resolve_path(path), encoding="utf-8") as handle:
        return json.load(handle)


def _sheet_ids(path: str) -> List[int]:
    with open(resolve_path(path), encoding="utf-8") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return [int(row["item_id"]) for row in csv.DictReader(io.StringIO(body))]


def _flag_class(item_id: int, strict: set, anyf: set) -> str:
    if item_id in strict:
        return "strict"
    if item_id in anyf:
        return "any_not_strict"
    return "unflagged"


def build(force: bool, out_dir: str) -> Dict:
    records = {r["id"]: r for r in _load(EX2_RESULTS)["results"] if r.get("counterfactual_valid")}
    membership, _ = stratify(_load(EX6_SCORES))
    rescan = _load(RESCAN)["report"]
    strict, anyf = set(rescan["flagged_strict_ids"]), set(rescan["flagged_any_ids"])
    ex8 = _load(EX8_MANIFEST)
    ex8_q1_ids = {int(k) for k in ex8["stratum_membership"]}
    ex8_q1_double = sorted(ex8["q1"]["double_block_ids"])
    ex8_q2_ids = set(_sheet_ids(EX8_Q2_SHEET))
    assert len(records) == 860 and len(ex8_q2_ids) == 55 and len(ex8_q1_ids) == 100

    rng = random.Random(SEED_SAMPLE)

    # --- Sheet 1 (Q2) blocks ---------------------------------------------------------
    overlap_strict = sorted(ex8_q2_ids & strict)
    others = sorted(ex8_q2_ids - strict)
    rng.shuffle(others)
    overlap = overlap_strict + sorted(others[:OVERLAP_Q2_OTHERS])

    s1 = sorted(strict - ex8_q2_ids)
    on_sheet = set(overlap) | set(s1)
    bc = sorted(i for i in ex8_q1_ids if membership[i] in ("B", "C") and i not in on_sheet)
    on_sheet |= set(bc)
    s2_pool = sorted((anyf - strict) - on_sheet)
    rng.shuffle(s2_pool)
    s2 = sorted(s2_pool[:S2_SIZE])

    q2_blocks = {"O": overlap, "S1": s1, "S2": s2, "BC": bc}
    rng_q2 = random.Random(SEED_Q2)
    q2_order: List[int] = []
    q2_bounds: Dict[str, List[int]] = {}
    for name in ("O", "S1", "S2", "BC"):
        block = list(q2_blocks[name])
        rng_q2.shuffle(block)
        q2_bounds[name] = [len(q2_order) + 1, len(q2_order) + len(block)]
        q2_order.extend(block)
    assert len(set(q2_order)) == len(q2_order)

    # --- Sheet 2 (Q1) blocks ---------------------------------------------------------
    pool_q1 = list(ex8_q1_double)
    rng.shuffle(pool_q1)
    q1_overlap = sorted(pool_q1[:OVERLAP_Q1])
    q1_s1 = sorted(i for i in s1 if i not in ex8_q1_ids)
    q1_s2 = sorted(i for i in s2 if i not in ex8_q1_ids)
    q1_blocks = {"O1": q1_overlap, "S1": q1_s1, "S2": q1_s2}
    rng_q1 = random.Random(SEED_Q1)
    q1_order: List[int] = []
    q1_bounds: Dict[str, List[int]] = {}
    for name in ("O1", "S1", "S2"):
        block = list(q1_blocks[name])
        rng_q1.shuffle(block)
        q1_bounds[name] = [len(q1_order) + 1, len(q1_order) + len(block)]
        q1_order.extend(block)

    # --- rows (same shape as ex8) ------------------------------------------------------
    def options(r: Dict) -> Dict:
        o = r["options"]
        return {"option_a": o[0], "option_b": o[1], "option_c": o[2], "option_d": o[3]}

    q2_rows = [{"item_id": i, "question": records[i]["question"], **options(records[i]),
                "passage": records[i]["counterfactual_passage"], "stated_answer": "", "notes": ""}
               for i in q2_order]
    q1_rows = [{"item_id": i, "question": records[i]["question"], **options(records[i]),
                "gold_answer": records[i]["correct_answer"], "passage": records[i]["passage"],
                "rating": "", "unusable": "", "notes": ""}
               for i in q1_order]
    for columns in (Q1_COLUMNS, Q2_COLUMNS):
        assert not (set(columns) & FORBIDDEN), columns
    assert "gold_answer" not in Q2_COLUMNS

    out = resolve_path(out_dir)
    paths = {name: ensure_parent(os.path.join(out, name)) for name in (Q2_SHEET, Q1_SHEET, MANIFEST, LOCK)}
    for name in (Q2_SHEET, Q1_SHEET, MANIFEST, LOCK):
        if os.path.exists(paths[name]) and not force:
            raise SystemExit(f"{paths[name]} exists; refusing to overwrite without --force.")
    _write_sheet(paths[Q2_SHEET], [AI_FREE_LINE] + list(Q2_HEADER), Q2_COLUMNS, q2_rows)
    _write_sheet(paths[Q1_SHEET], [AI_FREE_LINE] + list(Q1_HEADER), Q1_COLUMNS, q1_rows)

    # --- manifest: cells for IPW, never shown to the annotator --------------------------
    cell_of = {i: f"{_flag_class(i, strict, anyf)}|{membership[i]}" for i in records}
    populations: Dict[str, int] = {}
    for cell in cell_of.values():
        populations[cell] = populations.get(cell, 0) + 1

    manifest = {
        "what": "E2 blind sheets for one AI-free annotator. No score, class, tier, flag, cell or "
                "stratum appears in either sheet; priority is row order only.",
        "built": "2026-09-28",
        "sources": {"ex2_results": EX2_RESULTS, "ex6_scores": EX6_SCORES, "rescan": RESCAN,
                    "ex8_manifest": EX8_MANIFEST, "ex8_q2_sheet": EX8_Q2_SHEET},
        "seeds": {"sample": SEED_SAMPLE, "q2_order": SEED_Q2, "q1_order": SEED_Q1},
        "order_of_work": "Sheet 1 (Q2) first and returned before Sheet 2 (Q1) is issued; "
                         "different days.",
        "q2": {"file": Q2_SHEET, "n": len(q2_order),
               "blocks": {k: sorted(v) for k, v in q2_blocks.items()},
               "priority_bounds_1_indexed": q2_bounds,
               "overlap_ex8_q2_labels_exist_for": sorted(overlap),
               "overlap_rule": f"all flagged_strict ex8 Q2 items + {OVERLAP_Q2_OTHERS} seeded "
                               "random of the rest"},
        "q1": {"file": Q1_SHEET, "n": len(q1_order),
               "blocks": {k: sorted(v) for k, v in q1_blocks.items()},
               "priority_bounds_1_indexed": q1_bounds,
               "overlap_rule": f"{OVERLAP_Q1} seeded random of the ex8 Q1 double block"},
        "ipw": {
            "cells": "flag class (strict / any_not_strict / unflagged, from the ex7 rescan) x "
                     "ex8 stratum (A / B / C, KDA_cont x F terciles)",
            "populations": dict(sorted(populations.items())),
            "cell_of": {str(i): cell_of[i] for i in sorted(records)},
            "rule": "inclusion fraction = labelled items in cell / population of cell, "
                    "computed at analysis time from the returned sheets",
        },
    }
    with open(paths[MANIFEST], "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)

    lock = {
        "what": "SHA-256 of the E2 sheets and manifest as issued. Re-verified before scoring.",
        "built": "2026-09-28",
        Q2_SHEET: _sha256(paths[Q2_SHEET]),
        Q1_SHEET: _sha256(paths[Q1_SHEET]),
        MANIFEST: _sha256(paths[MANIFEST]),
    }
    with open(paths[LOCK], "w", encoding="utf-8") as handle:
        json.dump(lock, handle, indent=1)
    return manifest


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    manifest = build(args.force, args.out_dir)
    for sheet in ("q2", "q1"):
        block = manifest[sheet]
        print(f"{sheet.upper()} {block['n']:3d} rows  " + "  ".join(
            f"{k}={len(v)} rows {block['priority_bounds_1_indexed'][k]}"
            for k, v in block["blocks"].items()))
    print("cell populations:", manifest["ipw"]["populations"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
