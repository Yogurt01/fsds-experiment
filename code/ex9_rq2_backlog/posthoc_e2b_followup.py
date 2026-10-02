"""POST-HOC, EXPLORATORY follow-up diagnostics (D4, D5, Q4B, X2) -- NOT pre-registered, NOT gated.

Declared 2026-10-02, after the E2b gate FAILED and after posthoc_e2b_diagnostics.py (D1, D3, D2,
X1) was committed. Nothing here can alter any pre-registered verdict: E2 FAILED, E2b FAILED, E3
blocked, H2/O4/O1 open. Committed data only; no annotation, no inference. Reuses the loaders of
posthoc_e2b_diagnostics.py and, for D5, ex7's recompute functions unchanged.

    D4   consensus negative set. Every rater's reading of every item on any Q2 sheet:
         annotators 1 and 2 (ex8), annotator 3 canonical (E2, independent, under the
         unclarified guide), annotator 4 (E2b). Annotator 3's RECONCILED reading is shown but
         never counted (post-hoc, not independent). Consensus = gold read by >= 2 of the four
         independent raters.
    D5   corpus figures excluding the 14 human-confirmed leaks (annotator 4 reads gold), through
         ex7's _metrics_for / _kda_estimators unchanged. The 30-item lexical exclusion is first
         recomputed and must reproduce the committed ex7 deltas exactly.
    Q4B  Qwen3-4B on the 139 passages annotator 4 reads as the TARGET, split by annotator 4's
         `conflict` flag: override rate on clean (conflict = no) vs conflicted (conflict = yes)
         passages, with the encoders alongside and Qwen's zero-context P at saturation.
    X2   AUC of KDA_cont, F, D, D' with conflict = no as the positive class: on all 156 E2b rows,
         and restricted to the 139 reads-target rows (interference without a failed substitution).
         Discussion material for future benchmark design only. `conflict` was never in any gate,
         and it shares a cause with F wherever residual gold survives.

Usage:
    python code/ex9_rq2_backlog/posthoc_e2b_followup.py --check D4   (then D5, Q4B, X2)
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex7_counterfactual_construction.recompute_prior_dependence import (  # noqa: E402
    _delta, _kda_estimators, _metrics_for,
)
from ex8_independent_labels.compare_metrics import load_metrics, read_q2  # noqa: E402
from ex9_rq2_backlog.e2_analysis import ANN1_Q2, ANN2_Q2, EX2_RUN, _wilson, scored_verdicts  # noqa: E402
from ex9_rq2_backlog.posthoc_e2b_diagnostics import (  # noqa: E402
    ENC_SCORES, METRICS, N_BOOTSTRAP, PD, QWEN_SCORES, SEED, _aucs, _ipw_weights, _load,
    _x1_block, context,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

A3_CANONICAL = "results/ex9_rq2_backlog/e2/e2_q2_sheet.annotator3.csv"
A3_RECONCILED = "results/ex9_rq2_backlog/e2/e2_q2_sheet.annotator3.reconciled.csv"
EX7_CORRECTED = "results/ex7_counterfactual_construction/prior_dependence_corrected_sciq.json"
OUT = "results/ex9_rq2_backlog/posthoc_e2b_{check}.json"
BANNER = ("POST-HOC EXPLORATORY DIAGNOSTIC (follow-up suite) -- not pre-registered, not gated. "
          "Cannot alter any verdict: E2 FAILED, E2b FAILED, E3 blocked, H2/O4/O1 open.")
SENTENCE = re.compile(r"(?<=[.!?])\s+")


# --------------------------------------------------------------------------------------- D4
def _snippet(item_id: int, ctx: Dict, records: Dict) -> str:
    scan = ctx["scans"].get(item_id, {})
    hits = [h for h in scan.get("hits", []) if h.get("answers_question")] or scan.get("hits", [])
    text = hits[0]["sentence"] if hits else records[item_id]["counterfactual_passage"]
    text = " ".join(text.split())
    return text if len(text) <= 140 else text[:137] + "..."


def check_d4(ctx: Dict) -> Dict:
    records = {r["id"]: r for r in _load(EX2_RUN)["results"]}
    raters = {
        "ann1": scored_verdicts(read_q2(ANN1_Q2), EX2_RUN),
        "ann2": scored_verdicts(read_q2(ANN2_Q2), EX2_RUN),
        "ann3_canonical": scored_verdicts(read_q2(A3_CANONICAL), EX2_RUN),
        "ann4": ctx["verdicts"],
    }
    reconciled = scored_verdicts(read_q2(A3_RECONCILED), EX2_RUN)
    items = sorted(set().union(*raters.values()))
    rows = []
    for i in items:
        votes = {name: r.get(i) for name, r in raters.items()}
        n_rated = sum(1 for x in votes.values() if x is not None)
        n_gold = sum(1 for x in votes.values() if x == "gold")
        if n_gold == 0 and reconciled.get(i) != "gold":
            continue
        rows.append({"item_id": i, "votes": votes, "ann3_reconciled_not_counted": reconciled.get(i),
                     "n_independent_raters": n_rated, "n_gold_votes": n_gold,
                     "flag": "strict" if i in ctx["strict"] else ("any_not_strict" if i in ctx["anyf"] else "unflagged"),
                     "gold": records[i]["correct_answer"], "target": records[i]["counterfactual_target"],
                     "snippet": _snippet(i, ctx, records)})
    consensus = [r for r in rows if r["n_gold_votes"] >= 2]
    coverage = collections.Counter(sum(1 for r in raters.values() if i in r) for i in items)
    return {"raters_counted": list(raters), "rule": ">= 2 gold votes among the 4 independent raters",
            "items_rated": len(items), "raters_per_item": dict(sorted(coverage.items())),
            "consensus_ids": [r["item_id"] for r in consensus], "n_consensus": len(consensus),
            "any_gold_vote_rows": rows,
            "note": "Items rated only by annotator 4 (E2b S3 block) can have at most 1 vote and cannot "
                    "reach consensus by construction."}


# --------------------------------------------------------------------------------------- D5
PP_KEYS = ("prior_dependent_rate_all_eligible", "both_correct_prior_dependent_pct",
           "context_verified_accuracy_with_fact", "raw_accuracy_with_fact_on_eligible")


def _max_shift_pp(deltas: Dict) -> Dict:
    out = {}
    for key in PP_KEYS:
        scale = 1.0 if key.endswith("_pct") else 100.0
        vals = [abs(block[key]["delta"]) * scale for block in deltas.values() if key in block]
        out[key] = max(vals) if vals else None
    return out


def check_d5(ctx: Dict) -> Dict:
    records = _load(EX2_RUN)["results"]
    committed = _load(EX7_CORRECTED)
    baseline = _metrics_for(records, [])
    lexical = sorted(ctx["strict"])
    lex_deltas = {t: _delta(baseline[t], m) for t, m in _metrics_for(records, lexical).items()}
    assert lex_deltas == committed["deltas_vs_published"]["strict"], "ex7 strict deltas not reproduced"
    human = sorted(i for i, x in ctx["verdicts"].items() if x == "gold")
    hum_metrics = _metrics_for(records, human)
    hum_deltas = {t: _delta(baseline[t], m) for t, m in hum_metrics.items()}
    kda = {name: _kda_estimators(records, ids) for name, ids in
           (("none", []), ("lexical_strict_30", lexical), ("human_confirmed_14", human))}
    for block in kda.values():
        block["retention_hard_pct"] = 100 * block["retention_hard"]
        block["retention_soft_pct"] = 100 * block["retention_soft"]
    return {
        "reproduction": "30-item lexical (flagged_strict) exclusion reproduces the committed ex7 "
                        "deltas exactly (asserted)",
        "exclusion_sets": {"lexical_strict_30": lexical, "human_confirmed_14": human,
                           "overlap": sorted(set(lexical) & set(human))},
        "per_target_human_confirmed": {t: {k: hum_deltas[t][k] for k in PP_KEYS if k in hum_deltas[t]}
                                       for t in hum_deltas},
        "max_abs_shift_pp": {"lexical_strict_30": _max_shift_pp(lex_deltas),
                             "human_confirmed_14": _max_shift_pp(hum_deltas)},
        "kda_estimators": kda,
        "criterion_checked": "ex7's conclusion: corrected corpus figures move by <= 1.5 pp",
    }


# --------------------------------------------------------------------------------------- Q4B
def check_q4b(ctx: Dict) -> Dict:
    target = sorted(i for i, x in ctx["verdicts"].items() if x == "target")
    split = {"clean_conflict_no": [i for i in target if ctx["conflict"][i] in ("no", "n")],
             "conflicted_conflict_yes": [i for i in target if ctx["conflict"][i] in ("yes", "y")]}
    weights = _ipw_weights(sorted(ctx["verdicts"]), ctx)
    qwen_items = {it["id"]: it["per_solver"][ctx["qwen"]] for it in _load(QWEN_SCORES)["items"]}

    def block(ids: Sequence[int], solver: str) -> Dict:
        k = sum(1 for i in ids if ctx["classes"][solver][i] == PD)
        num = sum(weights[i] for i in ids if ctx["classes"][solver][i] == PD)
        den = sum(weights[i] for i in ids)
        return {"override": k, "n": len(ids), "rate": k / len(ids) if ids else None,
                "wilson95": _wilson(k, len(ids)), "ipw_rate": num / den if den else None}

    out = {name: {"qwen3_4b": block(ids, ctx["qwen"]),
                  "encoder_ensemble": block(ids, "ENSEMBLE"),
                  **{s.split("/")[-1]: block(ids, s) for s in ctx["encoders"]}}
           for name, ids in split.items()}
    sat = {}
    for name, ids in split.items():
        over = [i for i in ids if ctx["classes"][ctx["qwen"]][i] == PD]
        sat[name] = {"qwen_P_eq_1_among_all": sum(1 for i in ids if qwen_items[i]["P"] == 1.0),
                     "qwen_P_eq_1_among_overrides": sum(1 for i in over if qwen_items[i]["P"] == 1.0),
                     "n": len(ids), "n_overrides": len(over)}
    by_flag = {}
    for flag in ("strict", "any_not_strict", "unflagged"):
        for name, ids in split.items():
            sub = [i for i in ids if (("strict" if i in ctx["strict"] else "any_not_strict"
                                       if i in ctx["anyf"] else "unflagged") == flag)]
            by_flag[f"{flag}|{name}"] = block(sub, ctx["qwen"])
    return {"split_sizes": {k: len(v) for k, v in split.items()}, "override": out,
            "qwen_zero_context_saturation": sat, "qwen_by_flag_and_conflict": by_flag,
            "note": "Override = Setting-C class prior_dependent on a passage a human reads as the target."}


# --------------------------------------------------------------------------------------- X2
def check_x2(ctx: Dict) -> Dict:
    metrics = load_metrics(ENC_SCORES)
    weights = _ipw_weights(sorted(ctx["verdicts"]), ctx)
    clean = lambda i: int(ctx["conflict"][i] in ("no", "n"))
    all_rows = {i: clean(i) for i in ctx["verdicts"]}
    target_rows = {i: clean(i) for i, x in ctx["verdicts"].items() if x == "target"}
    rename = lambda b: {("n_positive_conflict_no" if k == "n_positive_reads_target" else
                         "n_negative_conflict_yes" if k == "n_negative_reads_gold" else k): v
                        for k, v in b.items()}
    return {"all_156": rename(_x1_block(all_rows, metrics, ctx, weights)),
            "reads_target_139": rename(_x1_block(target_rows, metrics, ctx, weights)),
            "orientation": "positive = conflict no (clean passage), negative = conflict yes",
            "caveat": "Discussion material only. `conflict` was in no gate. Residual gold that "
                      "survives substitution depresses F, so F-containing metrics are favoured "
                      "wherever conflict coincides with a leak; the reads-target restriction "
                      "removes failed substitutions but not residual mentions."}


CHECKS = {"D4": check_d4, "D5": check_d5, "Q4B": check_q4b, "X2": check_x2}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", required=True, choices=list(CHECKS))
    args = parser.parse_args(argv)
    ctx = context()
    report = {"banner": BANNER, "check": args.check, **CHECKS[args.check](ctx)}
    out = resolve_path(OUT.format(check=args.check))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; refusing to overwrite.")
    with open(ensure_parent(out), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, default=list)
    print(BANNER)
    print(f"wrote {os.path.relpath(out, resolve_path('.'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
