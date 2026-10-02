# ex8 close-out — independent human labels for RQ2

**Status: closed.** This page is the summary. The evidence is in
[`rq2_annotation_results.md`](rq2_annotation_results.md), the five failure cases in
[`construction_failure_cases.md`](construction_failure_cases.md), and the corpus-level follow-up in
[`residual_leakage_rescan.md`](../ex7_counterfactual_construction/residual_leakage_rescan.md).

## Why ex8 existed

ex6 §14 showed that labels derived from Setting C cannot rank metrics derived from Setting C:
`MarginC`, half of `F`, reproduces the Setting-C label at AUC 1.0000 by construction. Every ex6
comparison within that family was therefore measuring closeness to the label's own definition. ex8
built labels that touch no metric and no Setting-C output:

- **Q1 — answerability.** 100 SciQ items: could an unaided student answer this? (1–4, collapsed to
  DEPENDENT / NOT_DEPENDENT.)
- **Q2 — context following.** 55 items: which option does the counterfactual passage state?

The sampling, the analysis, the κ gate and the decision rule were fixed before labelling, and the
blank sheets, the analysis plan and the analysis scripts are hash-locked. Two annotators labelled
both sheets. Both used AI for translation only, reading the English source alongside, each with a
different tool; no tool suggested any label.

## Verdicts

| Question | Answer | Basis |
|---|---|---|
| Are the labels reliable enough to use? | **Yes — κ gate PASSED.** Block κ 0.870 on the pre-registered 30 items; full-sample κ 0.680 | Plan §4: the block governs, and both are quoted together. Precision is limited: 5 positives in the block, and a one-directional calibration offset between raters |
| Is `F` closer to the human ordering than `KDA_cont`? | **Inconclusive** — 41/80, p = 0.911; replicated by annotator 2 at 40/80 | Pre-registered sign test. Not power-limited: power was 0.94 against a true rate of 70%, so no large difference exists on this dimension |
| Does `F` track independent labels? | **No, on Q1.** AUC 0.490 [0.356, 0.613]; 0.432 under annotator 2 | Confirms ex6 §14 on labels free of that circularity |
| Does `D` lead on Q1? | **Rater-dependent.** AUC 0.697 [0.581, 0.810] under annotator 1; [0.490, 0.759] under annotator 2. Spearman replicates (0.233 / 0.232) | Q1 proxies for zero-context answerability, i.e. for `P`, and `D` contains `(1−P)`: a built-in edge |
| Adopt a metric? | **No.** The decision rule's INCONCLUSIVE branch: do not adopt either | The committed hard / soft / exclusion estimators remain the method of record |

## Findings that need no metric

- **Prior-override against a human reading: 20.0% [15.0, 26.1].** Where a human confirms the
  counterfactual passage states the counterfactual answer, solvers still answer gold on one pair in
  five. Identical under both annotators. The closed-book NQ-finetuned T5 is worst, at 40%.
  **Replicated 2026-10-02:** corpus-weighted **19.0% [13.3, 25.7]** with a third rater on 139
  target passages; Qwen3-4B 61%
  ([`posthoc_e2b_diagnostics.md`](../ex9_rq2_backlog/posthoc_e2b_diagnostics.md) §D2).
- **Construction failures are real, and they manufacture `prior_dependent` labels.** In 5 of the 55
  Q2 items the passage still states the gold answer. All five are confirmed by a direct reading of
  the English, with no rater involved. In four of them the original answering clause survives
  verbatim: the substituter rewrote one surface form of the gold while the passage stated it in
  another — a plural, a fused token, or an untouched clause.

## What the corpus-level follow-up changed

The five failures exposed a blind spot in ex2's own leakage check, which counts only the surface
form the rewriter has just replaced and so reads 0 on every item. An expanded rescan of all 860
eligible SciQ passages:

| | Result |
|---|---|
| Passages that still state the gold where the question is answered | **30 / 860 (3.5%)**; 25 invisible to both existing counters; 26 on the `exact` tier |
| `prior_dependent` rate, flagged vs unflagged (ensemble) | **46.7% vs 11.6%** — 4.0× |
| Share of all `prior_dependent` labels that are artifacts | **6.0–8.2% pair-level, 8.7–12.2% ensemble** (a lower bound; the check is lexical) |
| Corrected corpus figures: prior-dependence, context-verified accuracy, hard/soft retention | Move by **1.5 pp or less**; hard retention 70.4% → 71.4%. No conclusion changes |
| ex6 Tier-1, family-vs-family gap (`D` − `KDA_cont`) | 0.275 → **0.249**. Claim 1 survives |

**Two readings of the same fact, kept apart.** Within Q2's sample about 30% of `prior_dependent`
labels are artifacts; across the corpus, 6–12%. The difference is a sampling effect: Q2 was drawn
from stratum A, where `KDA_cont` and `F` disagree most, and a failed substitution lands there by
construction (near-zero `F`, high `KDA_cont`). The flags confirm it: 12.7% of stratum A, 3.6% of B,
2.3% of C. **Quote ~30% only as the in-sample figure.**

## What ex8 did not settle

- **No uncontaminated instrument for context-following yet.** Q1 is a proxy for `P`. Q2 as built
  has only 5 negatives, and it shares a cause with `F`: a failed substitution makes both the human
  and `F` read "no change".
- **Causality.** The 4× enrichment of `prior_dependent` on leaking items is an association. Leaking
  passages may also differ in how extractive they are.
- **Semantic leaks.** The rescan is lexical. A paraphrase of the gold with no shared stems passes it.
- **Precision of κ.** The block rests on 5 positives. A larger double-annotated block would tighten
  the estimate; nothing in the production record bears on the gate status.

## Closed without further work

- **An English-only re-read of the Q1 block, and a third annotator on it.** Not pursued. The
  parallel English reading protocol and the use of different translation tools were confirmed, and
  the gate is decided.
- **More Q1 items for the sign test.** Not pursued. The test was not power-limited, and chasing a
  60% effect would need *m* = 199 for a difference too small to change which metric anyone uses.
- **OpenBookQA.** Closed as a stress test in ex7 §11.

## Carried forward

Into the one-week RQ2 plan
([`rq2_research_synthesis.md`](../synthesis/rq2_research_synthesis.md) §7):

- **E1 — repair and re-run** the flagged passages against matched controls, to test whether the leak
  *causes* the `prior_dependent` labels.
- **E2 — enlarge Q2's negative class** with a new, AI-free annotator by over-sampling the flagged
  items. No Q1 pass is needed now that the gate has passed.
- **E3 — two-axis versus scalar**, scored on E2's labels.
- **E4 — the saturation decomposition** of the `(1−P)` gate, on committed data.

## Artifacts

| | |
|---|---|
| Results and gate | [`rq2_annotation_results.md`](rq2_annotation_results.md) — Part B (annotator 1, primary), Part D (annotator 2, gate and replication), Part C (LLM judge, supplementary only) |
| Pre-registration | [`analysis_plan_annotator2.md`](analysis_plan_annotator2.md); `results/ex8_independent_labels/*.LOCK.json` |
| Annotation guide | [`ANNOTATION_GUIDE_RQ2.md`](ANNOTATION_GUIDE_RQ2.md) |
| The five failure cases | [`construction_failure_cases.md`](construction_failure_cases.md) |
| Corpus-level rescan and corrected figures | [`residual_leakage_rescan.md`](../ex7_counterfactual_construction/residual_leakage_rescan.md); `code/ex7_counterfactual_construction/{rescan_residual_leakage,recompute_prior_dependence}.py` |
| Code | `code/ex8_independent_labels/` |
| Data | `results/ex8_independent_labels/` |
