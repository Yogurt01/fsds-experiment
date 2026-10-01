"""E3 under amendment 2 -- the pre-registered E3, run on E2b's labels. Refuses unless E2b PASSED.

Pre-registration: docs/ex9_rq2_backlog/e3_preregistration.md, amended by §7 of
docs/ex9_rq2_backlog/e2b_preregistration.md (locked together in e2b_prereg.LOCK.json):

  1. Label source: annotator 4 (E2b) wherever E3 said annotator 3 (E2); ex8 annotator 1 stays
     primary on ex8 items. E3's candidates, joint label, IPW, bootstrap and decision rule are
     imported from e3_two_axis.py unchanged.
  2. The gate check reads e2b_analysis.json, not e2_analysis.json.
  3. Secondary (no decision weight): the same evaluation restricted to the S1 u S2 u S3 items
     outside the 100 ex8 items -- the 88 the exploratory pass (e3_exploratory.md) never touched.

Usage:
    python code/ex9_rq2_backlog/e3_after_e2b.py --q1 <filled e2b_q1_sheet> --q2 <filled e2b_q2_sheet>
    python code/ex9_rq2_backlog/e3_after_e2b.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import tempfile
from typing import Dict, Optional, Sequence

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from ex9_rq2_backlog.e3_two_axis import (  # noqa: E402
    assemble, candidate_scores, evaluate, joint_labels, run,
)
from utils.paths import ensure_parent  # noqa: E402
from utils.paths import resolve as resolve_path  # noqa: E402

E2B_MANIFEST = "results/ex9_rq2_backlog/e2b/e2b_manifest.json"
E2B_REPORT = "results/ex9_rq2_backlog/e2b_analysis.json"
DEFAULT_OUT = "results/ex9_rq2_backlog/e3_two_axis.json"


EX8_MANIFEST = "results/ex8_independent_labels/annotation_manifest.json"


def unexplored_ids(manifest: Dict) -> set:
    """S1 u S2 u S3 (93 items), minus the 5 of them among the 100 ex8 items the exploratory pass used."""
    blocks = manifest["q2"]["blocks"]
    with open(resolve_path(EX8_MANIFEST), encoding="utf-8") as handle:
        explored = {int(k) for k in json.load(handle)["stratum_membership"]}
    return (set(blocks["S1"]) | set(blocks["S2"]) | set(blocks["S3"])) - explored


def execute(q1: str, q2: str, manifest: Dict, n_bootstrap: Optional[int] = None) -> Dict:
    scores = candidate_scores()
    kwargs = {} if n_bootstrap is None else {"n_bootstrap": n_bootstrap}
    report = run(q1, q2, manifest, scores, **kwargs)
    cell_of = {int(k): v for k, v in manifest["ipw"]["cell_of"].items()}
    q1_all, q2_all, _ = assemble(q1, q2, 1)
    subset = unexplored_ids(manifest)
    labels = {i: v for i, v in joint_labels(q1_all, q2_all).items() if i in subset}
    report["secondary_unexplored_S1_S2_S3"] = evaluate(labels, scores, cell_of,
                                                       manifest["ipw"]["populations"], **kwargs)
    report["amendment"] = "E3 amendment 2 (e2b_preregistration.md s7): label source annotator 4"
    return report


def self_test() -> int:
    with open(resolve_path(E2B_MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    q2_ids = [i for b in manifest["q2"]["blocks"].values() for i in b]
    q1_ids = [i for b in manifest["q1"]["blocks"].values() for i in b]
    rng = random.Random(3)
    with tempfile.TemporaryDirectory() as tmp:
        q2 = os.path.join(tmp, "q2.csv")
        q1 = os.path.join(tmp, "q1.csv")
        with open(resolve_path("results/ex2_counterfactual/results_counterfactual_sciq_test_full.json"),
                  encoding="utf-8") as handle:
            records = {r["id"]: r for r in json.load(handle)["results"]}
        with open(q2, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["item_id", "stated_answer", "conflict"])
            writer.writeheader()
            for i in q2_ids:
                writer.writerow({"item_id": i, "conflict": "no",
                                 "stated_answer": "abcd"[records[i]["counterfactual_target_idx"]]})
        with open(q1, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["item_id", "rating", "unusable"])
            writer.writeheader()
            for i in q1_ids:
                writer.writerow({"item_id": i, "rating": rng.choice("1234"), "unusable": ""})
        rep = execute(q1, q2, manifest, n_bootstrap=50)
    primary, secondary = rep["primary"], rep["secondary_unexplored_S1_S2_S3"]
    sources = primary["label_sources"]
    ok = (primary["n"] == 188 and secondary["n"] == 88 and sources["q1_e2_q2_e2"] == 88
          and "decision" in primary and "decision" in secondary)
    print(f"{'PASS' if ok else 'FAIL'}  joint population {primary['n']} (expect 188), "
          f"unexplored subset {secondary['n']} (expect 88), sources {sources}, "
          f"primary {primary['decision']['verdict']}")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--q1")
    parser.add_argument("--q2")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not (args.q1 and args.q2):
        parser.error("--q1 and --q2 are required")
    if not os.path.exists(resolve_path(E2B_REPORT)):
        raise SystemExit("No E2b result; E3 stays blocked.")
    with open(resolve_path(E2B_REPORT), encoding="utf-8") as handle:
        gate = json.load(handle)["gate"]["verdict"]
    if gate != "PASSED":
        raise SystemExit(f"E2b gate is {gate}; E3 stays blocked.")
    with open(resolve_path(E2B_MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    report = execute(args.q1, args.q2, manifest)
    report["inputs"] = {"q1": args.q1, "q2": args.q2, "e2b_gate": gate}
    out = resolve_path(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{args.out} exists; refusing to overwrite.")
    with open(ensure_parent(out), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: v["decision"] for k, v in report.items()
                      if isinstance(v, dict) and "decision" in v}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
