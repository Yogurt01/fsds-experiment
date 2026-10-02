"""POST-HOC, EXPLORATORY diagnostics on E2b's labels -- NOT pre-registered, NOT gated.

Declared 2026-10-02, after the E2b gate FAILED (docs/ex9_rq2_backlog/e2b_gate_result.md) and
after that result was committed. Nothing here can alter any pre-registered verdict: E2 FAILED,
E2b FAILED, E3 blocked, H2/O4/O1 open. Every number below is descriptive or exploratory and is
reported with its caveat. Inputs are committed data only; no annotation, no inference.

Labels: annotator 4's E2b Q2 sheet, scored by e2_analysis.scored_verdicts (amendment 1).

    D1  solver behaviour on human-confirmed leaks. Share of prior_dependent labels per solver
        (4 encoders, ensemble, Qwen3-4B) in: G1 the passages annotator 4 reads as GOLD;
        G2 flagged_strict passages read as TARGET; G3a unflagged passages read as TARGET;
        G3b every unflagged eligible passage. Plus the share of all corpus prior_dependent
        labels that sit on G1 (the human-confirmed artifact share).
    D3  lexical rescan signals vs human readings. Rescan features (strict / any, matcher,
        tier, E1 repair class) cross-tabbed against read-gold and conflict; precision/recall of
        the simple single-feature rules only -- no rule is searched for or tuned.
    D2  prior-override rate: pairs (item x solver) where annotator 4 reads the TARGET and the
        solver still answers gold, IPW over the E2 cells, cell-stratified item bootstrap.
        First reproduces ex8's 40/200 = 20.0% on annotator 1's labels.
    X1  Q2-axis AUC of KDA_cont, F, D, D' separating reads-target (positive) from reads-gold.
        Unweighted and IPW, cell-stratified bootstrap. First reproduces ex8's Q2 AUCs (F 0.964,
        D 0.868, KDA_cont 0.072). Sensitivity excluding flagged_strict items.
        CAVEAT: a failed substitution makes a human read gold AND drives F to ~0, so F (and D,
        D') are advantaged mechanically on this axis.

Usage:
    python code/ex9_rq2_backlog/posthoc_e2b_diagnostics.py --check D1   (then D3, D2, X1)
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from typing import Dict, List, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex8_independent_labels.compare_metrics import auc, load_metrics, read_q2  # noqa: E402
from ex9_rq2_backlog.e2_analysis import ANN1_Q2, EX2_RUN, _wilson, scored_verdicts  # noqa: E402
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

A4_Q2 = "results/ex9_rq2_backlog/e2b/e2b_q2_sheet.annotator4.csv"
A4_SHA_EXPECTED = "f446c07629d2cc85f4a43ea6e2ad0e993823fbb99227e90a3d24006ca4abe0c0"
E2B_MANIFEST = "results/ex9_rq2_backlog/e2b/e2b_manifest.json"
EX8_MANIFEST = "results/ex8_independent_labels/annotation_manifest.json"
RESCAN = "results/ex7_counterfactual_construction/residual_leakage_rescan_sciq.json"
E1_ARMS = "results/ex9_rq2_backlog/e1_arms.json"
ENC_SCORES = "results/ex6_psfd_score/psfd_scores_sciq_test_full.json"
QWEN_SCORES = "results/ex6_psfd_score/psfd_scores_qwen3_4b_sciq.json"
OUT = "results/ex9_rq2_backlog/posthoc_e2b_{check}.json"

BANNER = ("POST-HOC EXPLORATORY DIAGNOSTIC -- not pre-registered, not gated. Cannot alter any "
          "verdict: E2 FAILED, E2b FAILED, E3 blocked, H2/O4/O1 open.")
PD = "prior_dependent"
N_BOOTSTRAP = 2000
SEED = 20261002
METRICS = ("KDA_cont", "F", "D", "D_prime")


def _load(path: str) -> Dict:
    with open(resolve_path(path), encoding="utf-8") as handle:
        return json.load(handle)


def _sha(path: str) -> str:
    import hashlib
    with open(resolve_path(path), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def context() -> Dict:
    assert _sha(A4_Q2) == A4_SHA_EXPECTED, "annotator 4 Q2 sheet changed since the E2b result"
    rescan = _load(RESCAN)
    manifest = _load(E2B_MANIFEST)
    enc, qwen = _load(ENC_SCORES), _load(QWEN_SCORES)
    classes: Dict[str, Dict[int, str]] = {s: {} for s in enc["solvers"] + ["ENSEMBLE"] + qwen["solvers"]}
    for item in enc["items"]:
        for s in enc["solvers"]:
            classes[s][item["id"]] = item["per_solver"][s]["counterfactual_class"]
        classes["ENSEMBLE"][item["id"]] = item["ensemble_counterfactual_class"]
    for item in qwen["items"]:
        for s in qwen["solvers"]:
            classes[s][item["id"]] = item["per_solver"][s]["counterfactual_class"]
    return {
        "verdicts": scored_verdicts(read_q2(A4_Q2), EX2_RUN),
        "conflict": _conflicts(),
        "strict": set(rescan["report"]["flagged_strict_ids"]),
        "anyf": set(rescan["report"]["flagged_any_ids"]),
        "scans": {s["id"]: s for s in rescan["items"]},
        "cell_of": {int(k): v for k, v in manifest["ipw"]["cell_of"].items()},
        "populations": manifest["ipw"]["populations"],
        "classes": classes,
        "encoders": enc["solvers"],
        "qwen": qwen["solvers"][0],
        "eligible": [item["id"] for item in enc["items"]],
    }


def _conflicts() -> Dict[int, str]:
    import csv
    import io
    with open(resolve_path(A4_Q2), encoding="utf-8", newline="") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return {int(r["item_id"]): r["conflict"].strip().lower() for r in csv.DictReader(io.StringIO(body))}


def _ipw_weights(labelled: Sequence[int], ctx: Dict) -> Dict[int, float]:
    counts = collections.Counter(ctx["cell_of"][i] for i in labelled)
    return {i: ctx["populations"][ctx["cell_of"][i]] / counts[ctx["cell_of"][i]] for i in labelled}


def _rate(ids: Sequence[int], cls: Dict[int, str]) -> Dict:
    k = sum(1 for i in ids if cls[i] == PD)
    return {"prior_dependent": k, "n": len(ids), "rate": k / len(ids) if ids else None,
            "wilson95": _wilson(k, len(ids))}


# --------------------------------------------------------------------------------------- D1
def check_d1(ctx: Dict) -> Dict:
    v = ctx["verdicts"]
    groups = {
        "G1_human_reads_gold": sorted(i for i, x in v.items() if x == "gold"),
        "G2_strict_human_reads_target": sorted(i for i, x in v.items() if x == "target" and i in ctx["strict"]),
        "G3a_unflagged_human_reads_target": sorted(i for i, x in v.items() if x == "target" and i not in ctx["anyf"]),
        "G3b_unflagged_all_eligible": sorted(i for i in ctx["eligible"] if i not in ctx["anyf"]),
    }
    table = {s: {g: _rate(ids, ctx["classes"][s]) for g, ids in groups.items()} for s in ctx["classes"]}
    g1 = set(groups["G1_human_reads_gold"])
    pairs = [(i, s) for s in ctx["encoders"] for i in ctx["eligible"] if ctx["classes"][s][i] == PD]
    ens = [i for i in ctx["eligible"] if ctx["classes"]["ENSEMBLE"][i] == PD]
    qw = [i for i in ctx["eligible"] if ctx["classes"][ctx["qwen"]][i] == PD]
    share = {
        "encoder_pair_level": {"on_G1": sum(1 for i, _ in pairs if i in g1), "total": len(pairs)},
        "ensemble": {"on_G1": sum(1 for i in ens if i in g1), "total": len(ens)},
        "qwen3_4b": {"on_G1": sum(1 for i in qw if i in g1), "total": len(qw)},
    }
    for block in share.values():
        block["share"] = block["on_G1"] / block["total"]
    return {"groups": {g: {"n": len(ids), "ids": ids if len(ids) <= 40 else None} for g, ids in groups.items()},
            "prior_dependent_by_solver_and_group": table,
            "human_confirmed_artifact_share": share,
            "note": "G1 is a near-census of human-gold passages: the IPW estimate is ~14 in the 860. "
                    "The artifact share is a lower bound only for passages no human labelled."}


# --------------------------------------------------------------------------------------- D3
def _features(i: int, ctx: Dict, e1_class: Dict[int, str]) -> Dict:
    scan = ctx["scans"].get(i, {})
    strict_m = set(scan.get("strict_matchers", []))
    return {
        "flag": "strict" if i in ctx["strict"] else ("any_not_strict" if i in ctx["anyf"] else "unflagged"),
        "tier": scan.get("tier", "?"),
        "strict_has_morphological": bool(strict_m & {"morphological", "morphological_stem"}),
        "strict_has_glued": "glued" in strict_m,
        "strict_has_fragment": "fragment" in strict_m,
        "strict_fragment_only": strict_m == {"fragment"},
        "any_matchers": "+".join(scan.get("matchers", [])) or "none",
        "e1_class": e1_class.get(i, "not_strict"),
    }


def check_d3(ctx: Dict) -> Dict:
    arms = _load(E1_ARMS)
    e1_class = {i: "repairable" for i in arms["primary_flagged_ids"]}
    e1_class.update({i: "fragment_only" for i in arms["excluded"]["fragment_only"]})
    e1_class.update({i: "compound_only" for i in arms["excluded"]["compound_only"]})
    v, c = ctx["verdicts"], ctx["conflict"]
    labelled = sorted(v)
    feats = {i: _features(i, ctx, e1_class) for i in labelled}

    def crosstab(key: str) -> Dict:
        out: Dict[str, Dict] = {}
        for i in labelled:
            cell = out.setdefault(str(feats[i][key]), {"n": 0, "reads_gold": 0, "conflict_yes": 0})
            cell["n"] += 1
            cell["reads_gold"] += int(v[i] == "gold")
            cell["conflict_yes"] += int(c[i] in ("yes", "y"))
        return dict(sorted(out.items()))

    def rule(name: str, pred, target) -> Dict:
        tp = sum(1 for i in labelled if pred(i) and target(i))
        fp = sum(1 for i in labelled if pred(i) and not target(i))
        fn = sum(1 for i in labelled if not pred(i) and target(i))
        return {"rule": name, "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None}

    gold = lambda i: v[i] == "gold"
    conf = lambda i: c[i] in ("yes", "y")
    rules_gold = [
        rule("flagged_strict", lambda i: feats[i]["flag"] == "strict", gold),
        rule("flagged_any", lambda i: feats[i]["flag"] != "unflagged", gold),
        rule("strict & morphological", lambda i: feats[i]["strict_has_morphological"], gold),
        rule("strict & glued", lambda i: feats[i]["strict_has_glued"], gold),
        rule("strict & fragment", lambda i: feats[i]["strict_has_fragment"], gold),
        rule("strict & E1-repairable", lambda i: feats[i]["e1_class"] == "repairable", gold),
    ]
    rules_conflict = [
        rule("flagged_strict", lambda i: feats[i]["flag"] == "strict", conf),
        rule("flagged_any", lambda i: feats[i]["flag"] != "unflagged", conf),
    ]
    return {"n_labelled": len(labelled),
            "crosstabs": {k: crosstab(k) for k in ("flag", "tier", "e1_class", "strict_has_morphological",
                                                    "strict_has_glued", "strict_has_fragment",
                                                    "strict_fragment_only", "any_matchers")},
            "single_feature_rules_for_reads_gold": rules_gold,
            "single_feature_rules_for_conflict": rules_conflict,
            "note": "Only pre-listed single-feature rules; nothing searched or tuned. Unflagged items "
                    "have no matcher features by construction."}


# --------------------------------------------------------------------------------------- D2
def _override(items: Sequence[int], solvers: Sequence[str], ctx: Dict,
              weights: Optional[Dict[int, float]] = None) -> Dict:
    pairs = [(i, s) for i in items for s in solvers]
    k = sum(1 for i, s in pairs if ctx["classes"][s][i] == PD)
    out = {"pairs": len(pairs), "override": k, "rate": k / len(pairs) if pairs else None,
           "wilson95_unclustered": _wilson(k, len(pairs))}
    if weights is not None:
        num = sum(weights[i] for i, s in pairs if ctx["classes"][s][i] == PD)
        den = sum(weights[i] for i, s in pairs)
        out["ipw_rate"] = num / den if den else None
    return out


def check_d2(ctx: Dict) -> Dict:
    ann1 = scored_verdicts(read_q2(ANN1_Q2), EX2_RUN)
    repro = _override([i for i, x in ann1.items() if x == "target"], ctx["encoders"], ctx)
    assert (repro["override"], repro["pairs"]) == (40, 200), repro

    v = ctx["verdicts"]
    weights = _ipw_weights(sorted(v), ctx)
    target = sorted(i for i, x in v.items() if x == "target")
    main = _override(target, ctx["encoders"], ctx, weights)
    by_cell: Dict[str, List[int]] = collections.defaultdict(list)
    for i in target:
        by_cell[ctx["cell_of"][i]].append(i)
    rng = random.Random(SEED)
    draws = []
    for _ in range(N_BOOTSTRAP):
        picks = [rng.choice(m) for m in by_cell.values() for _ in m]
        num = sum(weights[i] for i in picks for s in ctx["encoders"] if ctx["classes"][s][i] == PD)
        den = sum(weights[i] for i in picks) * len(ctx["encoders"])
        draws.append(num / den)
    draws.sort()
    main["ipw_cell_bootstrap95"] = [draws[int(0.025 * N_BOOTSTRAP)], draws[int(0.975 * N_BOOTSTRAP) - 1]]
    return {
        "reproduction_ex8_annotator1": repro,
        "e2b_encoders": main,
        "e2b_per_solver": {s: _override(target, [s], ctx, weights) for s in ctx["encoders"]},
        "e2b_qwen3_4b": _override(target, [ctx["qwen"]], ctx, weights),
        "e2b_by_flag": {f: _override([i for i in target if (("strict" if i in ctx["strict"] else
                                      "any_not_strict" if i in ctx["anyf"] else "unflagged") == f)],
                                     ctx["encoders"], ctx)
                        for f in ("strict", "any_not_strict", "unflagged")},
        "definition": "pairs (human reads TARGET x solver) whose Setting-C class is prior_dependent; "
                      "ex8's definition, reproduced exactly on annotator 1 (40/200)",
    }


# --------------------------------------------------------------------------------------- X1
def _aucs(labels: Dict[int, int], metrics: Dict, weights: Optional[Dict[int, float]]) -> Dict:
    pos = [i for i, y in labels.items() if y == 1]
    neg = [i for i, y in labels.items() if y == 0]
    out = {}
    for m in METRICS:
        if weights is None:
            out[m] = auc([metrics[i][m] for i in pos], [metrics[i][m] for i in neg])
        else:
            out[m] = auc([metrics[i][m] for i in pos], [metrics[i][m] for i in neg],
                         [weights[i] for i in pos], [weights[i] for i in neg])
    return out


def _x1_block(labels: Dict[int, int], metrics: Dict, ctx: Dict, weights: Dict[int, float]) -> Dict:
    n_pos = sum(labels.values())
    n_neg = len(labels) - n_pos
    block = {"n_positive_reads_target": n_pos, "n_negative_reads_gold": n_neg,
             "unweighted": _aucs(labels, metrics, None), "ipw": _aucs(labels, metrics, weights)}
    if n_neg < 5:
        block["note"] = f"only {n_neg} negative(s): AUC not interpretable"
        return block
    by_cell: Dict[str, List[int]] = collections.defaultdict(list)
    for i in labels:
        by_cell[ctx["cell_of"][i]].append(i)
    rng = random.Random(SEED)
    draws = {k: {m: [] for m in METRICS} for k in ("unweighted", "ipw")}
    for _ in range(N_BOOTSTRAP):
        picks = [rng.choice(m) for m in by_cell.values() for _ in m]
        pos = [i for i in picks if labels[i] == 1]
        neg = [i for i in picks if labels[i] == 0]
        if not pos or not neg:
            continue
        for m in METRICS:
            draws["unweighted"][m].append(auc([metrics[i][m] for i in pos], [metrics[i][m] for i in neg]))
            draws["ipw"][m].append(auc([metrics[i][m] for i in pos], [metrics[i][m] for i in neg],
                                       [weights[i] for i in pos], [weights[i] for i in neg]))
    for k in draws:
        block[f"{k}_bootstrap95"] = {}
        for m in METRICS:
            d = sorted(draws[k][m])
            block[f"{k}_bootstrap95"][m] = [d[int(0.025 * len(d))], d[min(int(0.975 * len(d)), len(d) - 1)]]
    return block


def check_x1(ctx: Dict) -> Dict:
    metrics = load_metrics(ENC_SCORES)
    ann1 = scored_verdicts(read_q2(ANN1_Q2), EX2_RUN)
    repro_labels = {i: int(x == "target") for i, x in ann1.items() if x in ("target", "gold")}
    repro = _aucs(repro_labels, metrics, None)
    assert round(repro["F"], 3) == 0.964 and round(repro["D"], 3) == 0.868 and \
        round(repro["KDA_cont"], 3) == 0.072, repro

    v = ctx["verdicts"]
    weights = _ipw_weights(sorted(v), ctx)
    labels = {i: int(x == "target") for i, x in v.items() if x in ("target", "gold")}
    no_strict = {i: y for i, y in labels.items() if i not in ctx["strict"]}
    return {
        "reproduction_ex8_annotator1_unweighted": repro,
        "primary_exploratory": _x1_block(labels, metrics, ctx, weights),
        "sensitivity_excluding_strict": _x1_block(no_strict, metrics, ctx, weights),
        "excluded_none_readings": sorted(i for i, x in v.items() if x not in ("target", "gold")),
        "caveat": "A failed substitution makes a human read gold AND drives F toward 0, so F and every "
                  "F-containing metric (D, D') are advantaged by construction on this axis. Positive "
                  "class = reads target (ex8's orientation).",
    }


CHECKS = {"D1": check_d1, "D3": check_d3, "D2": check_d2, "X1": check_x1}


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
