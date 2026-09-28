"""E1 arms -- repair, neutral-deletion and matched controls. Pure text, no inference.

Builds the three passage sets that E1 re-scores (docs/ex9_rq2_backlog/e1_preregistration.md):

    R  repair          every residual gold form left by ex2's substituter is rewritten to the
                       counterfactual target, case-preserved -- what ex2 would have produced had
                       it swept every surface form instead of the one it matched
    N  neutral         the same spans are rewritten to a neutral noun phrase ("substance(s)",
                       with "this/these" where no determiner stands), so the gold is removed
                       WITHOUT adding counterfactual-target mentions
    C  controls        unflagged items matched on pre-treatment covariates; the repair is a
                       byte-identical no-op on them, so they are a pipeline null check. Two
                       sets, because the two confounds cannot be matched at once (below)

Residual spans are exactly the R1-R3 hits of the committed ex7 rescan (`scan_item`): exact,
glued, morphological and morphological_stem, outside the inserted target. Two kinds of item
are EXCLUDED, not repaired, because no lexical rewrite can fix them without making a new
defect:

    fragment-only   the only answering residual is a clause carrying the gold's stems with no
                    single surface form to rewrite (ids 146, 209, 222, 522, 750, 814)
    compound-only   the only answering residual is the gold string fused inside a different
                    word after a bound prefix ("exo|cuticle", "non|polar"); rewriting it
                    corrupts an unrelated term, which ex2's substituter avoided on purpose

A glued hit after a free word ("called|oxidants") is a missing space, not a compound; it is
repaired and the space restored.

Why two control sets. In every unflagged passage the gold-form count EQUALS the substitution
count (711/711 on the exact tier: the substituter rewrote every form there was), while a
flagged passage has more gold forms than substitutions by definition -- the surplus is the
residual. No single control can match a flagged item on both, so each confound gets its own
set, matched independently from the same pool:

    dose      passage length, n_substitutions (= target mentions in C), mean P
    extract   passage length, gold-form count in the original passage (extractiveness), mean P

Post-conditions, asserted before anything is written:
  * every R and N passage rescans with flagged_strict == False, or the item is moved to
    `still_flagged_after_repair` and kept out of the primary analysis;
  * repair and neutral are byte-identical no-ops on every control passage;
  * N passages contain no more target mentions than the committed C passage.

Usage:
    python code/ex9_rq2_backlog/repair_residuals.py            # writes results/ex9_rq2_backlog/e1_arms.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex2_counterfactual.counterfactual_passage import _match_case  # noqa: E402
from ex7_counterfactual_construction.rescan_residual_leakage import scan_item  # noqa: E402
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

EX2_RUN = "results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"
RESCAN = "results/ex7_counterfactual_construction/residual_leakage_rescan_sciq.json"
EX6_SCORES = "results/ex6_psfd_score/psfd_scores_sciq_test_full.json"
DEFAULT_OUT = "results/ex9_rq2_backlog/e1_arms.json"

REPAIRABLE_MATCHERS = ("exact", "glued", "morphological", "morphological_stem")

# Bound prefixes: a glued hit after one of these is a compound word, not a lost space.
BOUND_PREFIXES = {
    "anti", "bi", "de", "dis", "endo", "exo", "hyper", "hypo", "in", "inter", "intra",
    "macro", "micro", "mono", "multi", "non", "poly", "post", "pre", "re", "semi", "sub",
    "super", "trans", "tri", "un", "uni",
}

# Neutral phrase. The head noun carries number; "this/these" is added only where the
# residual has no determiner or modifier of its own, i.e. after a preposition or at the
# start of a sentence or heading.
NEUTRAL_SINGULAR, NEUTRAL_PLURAL = "substance", "substances"
PREPOSITIONS = {
    "about", "after", "against", "among", "at", "before", "between", "by", "during", "for",
    "from", "in", "into", "of", "on", "over", "through", "to", "toward", "under", "with",
    "within", "without",
}
SENTENCE_BREAK = re.compile(r"(^|[.!?:•\n]\s*|[—–]\s*)$")

MATCH_SEED = 20260928  # recorded for completeness; greedy matching below is deterministic


# ---------------------------------------------------------------------------------------
# Span selection
# ---------------------------------------------------------------------------------------


def _left_word(passage: str, start: int) -> str:
    """The alphabetic run fused immediately to the left of `start` ('' if none)."""
    i = start
    while i > 0 and passage[i - 1].isalpha():
        i -= 1
    return passage[i:start]


def is_compound(passage: str, span: Sequence[int]) -> bool:
    return _left_word(passage, span[0]).lower() in BOUND_PREFIXES


def residual_spans(scan: Dict, passage: str) -> Tuple[List[Dict], List[Dict]]:
    """(to_rewrite, left_alone) R1-R3 hits, non-overlapping, sorted by start."""
    rewrite, alone = [], []
    for hit in scan["hits"]:
        if hit["matcher"] not in REPAIRABLE_MATCHERS:
            continue
        if hit["matcher"] == "glued" and is_compound(passage, hit["span"]):
            alone.append(hit)
            continue
        rewrite.append(hit)
    rewrite.sort(key=lambda h: (h["span"][0], -h["span"][1]))
    merged: List[Dict] = []
    for hit in rewrite:
        if merged and hit["span"][0] < merged[-1]["span"][1]:
            continue  # nested in a longer span already chosen
        merged.append(hit)
    return merged, alone


# ---------------------------------------------------------------------------------------
# Rewrites
# ---------------------------------------------------------------------------------------


def _is_plural(surface: str) -> bool:
    last = surface.split()[-1].lower()
    return last.endswith("s") and not last.endswith(("ss", "us", "is"))


def _prev_token(passage: str, start: int) -> Tuple[str, int]:
    """Previous whitespace-delimited token (lowercased, stripped) and its start offset."""
    head = passage[:start].rstrip()
    match = re.search(r"(\S+)$", head)
    if not match:
        return "", 0
    return match.group(1).lower().strip("\"'(),;"), match.start(1)


def _fix_article(passage: str, start: int, replacement: str) -> Tuple[int, str]:
    """If an a/an article precedes the span, rewrite it to agree with `replacement`."""
    match = re.search(r"\b(a|an|A|An|AN)\s+$", passage[:start])
    if not match:
        return start, replacement
    article = "an" if replacement[:1].lower() in "aeiou" else "a"
    article = _match_case(match.group(1), article)
    return match.start(1), f"{article} {replacement}"


def neutral_phrase(passage: str, span: Sequence[int], surface: str) -> Tuple[int, str]:
    """(new_start, text) replacing passage[new_start:span[1]]."""
    start = span[0]
    plural = _is_plural(surface)
    head = NEUTRAL_PLURAL if plural else NEUTRAL_SINGULAR
    prev, _ = _prev_token(passage, start)
    at_break = bool(SENTENCE_BREAK.search(passage[:start].rstrip(" ")))
    if at_break or prev in PREPOSITIONS:
        phrase = ("these " if plural else "this ") + head
    else:
        phrase = head
    phrase = _match_case(surface, phrase)
    return _fix_article(passage, start, phrase)


def rewrite(passage: str, spans: Sequence[Dict], arm: str, target: str) -> str:
    """Apply one arm's rewrite to every span, right to left so offsets stay valid."""
    out = passage
    for hit in sorted(spans, key=lambda h: h["span"][0], reverse=True):
        start, end = hit["span"]
        surface = out[start:end]
        if arm == "repair":
            new_start, text = start, _match_case(surface, target)
        elif arm == "neutral":
            new_start, text = neutral_phrase(out, (start, end), surface)
        else:
            raise ValueError(arm)
        # A glued residual lost its space in the source; restore it.
        if new_start > 0 and out[new_start - 1].isalpha():
            text = " " + text
        out = out[:new_start] + text + out[end:]
    return out


def _count_target(passage: str, target: str) -> int:
    return len(re.findall(re.escape(target), passage, flags=re.IGNORECASE))


def _rescan(record: Dict, passage: str) -> Dict:
    return scan_item({**record, "counterfactual_passage": passage})


# ---------------------------------------------------------------------------------------
# Matched controls
# ---------------------------------------------------------------------------------------


def gold_form_count(record: Dict) -> int:
    """R1-R3 occurrences of the gold in the ORIGINAL passage (pre-treatment)."""
    scan = scan_item({**record, "counterfactual_passage": record["passage"],
                      "counterfactual_target": None})
    return sum(1 for h in scan["hits"] if h["matcher"] in REPAIRABLE_MATCHERS)


COVARIATES = ("passage_words", "n_substitutions", "gold_form_count", "mean_P")
CONTROL_SETS = {
    "dose": ("passage_words", "n_substitutions", "mean_P"),
    "extract": ("passage_words", "gold_form_count", "mean_P"),
}


def covariates(record: Dict, mean_p: float) -> Dict[str, float]:
    return {
        "passage_words": float(len(record["passage"].split())),
        "n_substitutions": float(record["n_substitutions"]),
        "gold_form_count": float(gold_form_count(record)),
        "mean_P": float(mean_p),
    }


def _sd(values: Sequence[float]) -> float:
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / max(1, len(values) - 1)) or 1.0


def match_controls(treated: Dict[int, Dict], pool: Dict[int, Dict],
                   keys: Sequence[str]) -> Dict[int, int]:
    """Greedy 1:1 nearest neighbour on pool-standardised `keys`, no replacement,
    treated items processed in id order; ties broken by the lower control id."""
    scale = {c: _sd([p[c] for p in pool.values()]) for c in keys}
    free = dict(pool)
    pairs: Dict[int, int] = {}
    for tid in sorted(treated):
        t = treated[tid]
        best = min(
            free,
            key=lambda cid: (
                sum(((t[c] - free[cid][c]) / scale[c]) ** 2 for c in keys),
                cid,
            ),
        )
        pairs[tid] = best
        del free[best]
    return pairs


def smd(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if not a or not b:
        return None
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / max(1, len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / max(1, len(b) - 1)
    pooled = math.sqrt((va + vb) / 2)
    return (ma - mb) / pooled if pooled else 0.0


# ---------------------------------------------------------------------------------------


def build(run_path: str, rescan_path: str, scores_path: str) -> Dict:
    with open(resolve_path(run_path), encoding="utf-8") as handle:
        run = json.load(handle)
    with open(resolve_path(rescan_path), encoding="utf-8") as handle:
        rescan = json.load(handle)
    with open(resolve_path(scores_path), encoding="utf-8") as handle:
        scores = json.load(handle)

    records = {r["id"]: r for r in run["results"] if r.get("counterfactual_valid")}
    scans = {s["id"]: s for s in rescan["items"]}
    mean_p = {it["id"]: it["ensemble"]["all"]["P_mean"] for it in scores["items"]}
    strict_ids = sorted(rescan["report"]["flagged_strict_ids"])
    any_ids = set(rescan["report"]["flagged_any_ids"])

    arms: List[Dict] = []
    excluded: Dict[str, List[int]] = {"fragment_only": [], "compound_only": []}
    still_flagged: List[int] = []

    for item_id in strict_ids:
        record, scan = records[item_id], scans[item_id]
        passage = record["counterfactual_passage"]
        target = record["counterfactual_target"]
        spans, alone = residual_spans(scan, passage)
        strict_rewrite = [h for h in spans if h["answers_question"]]
        if not strict_rewrite:
            reason = "compound_only" if any(h["answers_question"] for h in alone) else "fragment_only"
            excluded[reason].append(item_id)
            continue

        repaired = rewrite(passage, spans, "repair", target)
        neutral = rewrite(passage, spans, "neutral", target)
        after_r, after_n = _rescan(record, repaired), _rescan(record, neutral)
        clean = not after_r["flagged_strict"] and not after_n["flagged_strict"]
        if not clean:
            still_flagged.append(item_id)
        assert _count_target(neutral, target) <= _count_target(passage, target), item_id

        arms.append({
            "id": item_id,
            "group": "flagged",
            "primary": clean,
            "gold": record["correct_answer"],
            "target": target,
            "n_spans_rewritten": len(spans),
            "n_spans_left_alone": len(alone),
            "spans": [{"matcher": h["matcher"], "surface": h["surface"], "span": h["span"],
                       "answers_question": h["answers_question"]} for h in spans],
            "passage_C": passage,
            "passage_R": repaired,
            "passage_N": neutral,
            "rescan_after_R_strict_matchers": after_r["strict_matchers"],
            "rescan_after_N_strict_matchers": after_n["strict_matchers"],
            "target_mentions": {"C": _count_target(passage, target),
                                "R": _count_target(repaired, target),
                                "N": _count_target(neutral, target)},
        })

    # Matched controls for the arm items, from unflagged items on the same tier.
    treated_ids = [a["id"] for a in arms]
    tiers = {records[i]["substitution_tier"] for i in treated_ids}
    pool_ids = [
        i for i, r in records.items()
        if i not in any_ids and r["substitution_tier"] in tiers
    ]
    treated_cov = {i: covariates(records[i], mean_p[i]) for i in treated_ids}
    pool_cov = {i: covariates(records[i], mean_p[i]) for i in pool_ids}
    pairs_by_set = {
        name: match_controls(treated_cov, pool_cov, keys) for name, keys in CONTROL_SETS.items()
    }

    for set_name, pairs in pairs_by_set.items():
        for tid, cid in sorted(pairs.items()):
            record = records[cid]
            passage = record["counterfactual_passage"]
            spans, _ = residual_spans(scans[cid], passage)
            repaired = rewrite(passage, spans, "repair", record["counterfactual_target"])
            neutral = rewrite(passage, spans, "neutral", record["counterfactual_target"])
            assert repaired == passage and neutral == passage, ("control not a no-op", cid)
            arms.append({
                "id": cid,
                "group": f"control_{set_name}",
                "matched_to": tid,
                "primary": True,
                "gold": record["correct_answer"],
                "target": record["counterfactual_target"],
                "n_spans_rewritten": 0,
                "passage_C": passage,
                "passage_R": repaired,
                "passage_N": neutral,
            })

    balance = {
        set_name: {
            c: {
                "treated_mean": sum(treated_cov[i][c] for i in treated_ids) / len(treated_ids),
                "control_mean": sum(pool_cov[pairs[i]][c] for i in treated_ids) / len(treated_ids),
                "pool_mean": sum(p[c] for p in pool_cov.values()) / len(pool_cov),
                "smd_matched": smd([treated_cov[i][c] for i in treated_ids],
                                   [pool_cov[pairs[i]][c] for i in treated_ids]),
                "smd_unmatched": smd([treated_cov[i][c] for i in treated_ids],
                                     [p[c] for p in pool_cov.values()]),
            }
            for c in COVARIATES
        }
        for set_name, pairs in pairs_by_set.items()
    }
    overlap = sorted(set(pairs_by_set["dose"].values()) & set(pairs_by_set["extract"].values()))

    return {
        "what": "E1 arms: repaired (R), neutral-deletion (N) and matched-control passages.",
        "sources": {"ex2_run": run_path, "rescan": rescan_path, "ex6_scores": scores_path},
        "n_flagged_strict": len(strict_ids),
        "excluded": excluded,
        "n_arm_items": len(treated_ids),
        "still_flagged_after_repair": still_flagged,
        "primary_flagged_ids": [a["id"] for a in arms if a["group"] == "flagged" and a["primary"]],
        "control_pairs": {
            name: {str(k): v for k, v in sorted(pairs.items())}
            for name, pairs in pairs_by_set.items()
        },
        "control_sets_overlap": overlap,
        "control_pool": {"n": len(pool_ids), "tiers": sorted(tiers),
                         "rule": "counterfactual-eligible, not flagged_any, same substitution tier"},
        "matching": {"sets": {k: list(v) for k, v in CONTROL_SETS.items()}, "method":
                     "greedy 1:1 nearest neighbour, pool-SD-standardised Euclidean, no "
                     "replacement, treated in id order, ties to lower id",
                     "seed_recorded": MATCH_SEED, "balance": balance},
        "items": arms,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default=EX2_RUN)
    parser.add_argument("--rescan", default=RESCAN)
    parser.add_argument("--scores", default=EX6_SCORES)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    out = resolve_path(args.out)
    if os.path.exists(out) and not args.force:
        print(f"refusing to overwrite {out} (pass --force)")
        return 1
    report = build(args.run, args.rescan, args.scores)
    with open(ensure_parent(out), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, ensure_ascii=False)

    print(f"flagged_strict {report['n_flagged_strict']}  excluded {report['excluded']}")
    print(f"arm items {report['n_arm_items']}  still flagged after repair "
          f"{report['still_flagged_after_repair']}")
    print(f"primary flagged {len(report['primary_flagged_ids'])}: {report['primary_flagged_ids']}")
    for set_name, block in report["matching"]["balance"].items():
        print(f"control set '{set_name}' (matched on {CONTROL_SETS[set_name]})")
        for c, b in block.items():
            print(f"  {c:16s} treated {b['treated_mean']:8.3f} control {b['control_mean']:8.3f} "
                  f"SMD matched {b['smd_matched']:+.3f} (unmatched {b['smd_unmatched']:+.3f})")
    print(f"controls in both sets: {report['control_sets_overlap']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
