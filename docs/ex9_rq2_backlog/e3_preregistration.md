# E3 — Two-axis vs scalar: pre-registration

**Fixed 2026-09-28, before any E2 label existed.** Hash-locked in
`results/ex9_rq2_backlog/e2_e3_prereg.LOCK.json` with `e3_two_axis.py`. **E3 runs only if E2's gate
has PASSED.** The script reads `e2_analysis.json` and refuses otherwise.

## 1. Hypothesis

**H2** ([`rq2_research_synthesis.md`](../synthesis/rq2_research_synthesis.md) §6): prior
answerability and context-following are separate axes, so a two-component rule dominates every
scalar on a label that requires both. This resolves **O4**.

## 2. Joint label

| | Definition |
|---|---|
| **Positive** | Q1 **DEPENDENT** (rating 1–2) **and** Q2 reads the **counterfactual target** |
| **Negative** | every other item that carries both labels |

**Label sources are fixed now.** Ex8 annotator 1 is used wherever ex8 labelled the item, and
annotator 3 (E2) otherwise, per question. The mix of sources is reported in the output.

**Population:** every item that carries both a Q1 and a Q2 label. With both E2 sheets complete
that is 155 items: 55 stratum-A, 45 stratum-B/C, 21 S1 and 34 S2. The 35th S2 item is a stratum-A
item, already counted.

## 3. Candidates

All candidates are read from the committed ex6 ensemble over the four encoders. Nothing is fitted
or tuned on labels.

| Candidate | Score |
|---|---|
| **TWO** | `min(r(1−P̂), r(F̂)) + 1e-6·r(F̂)`. `r` is the average rank over **all 860** eligible items, computed without labels. It is conjunctive: an item ranks high only if it is both hard to answer unaided and context-following. Ties break on F̂ |
| KDA_cont, F, D, D′ | the four scalars |

**Why `min` of ranks.** It is the simplest conjunctive rule with no free parameter, and its "and"
matches the "and" in the joint label. A weighted or learned combination would need a fitting
step, which would have to be done on the labels.

**The E4 caveat does not bite here.** E4's tie block (P̂ saturated at 1.0) is a Qwen3-4B
phenomenon. The encoder ensemble's P̂ takes 860 distinct values over 860 items, so r(1−P̂) has
no ties. If E3 were later rerun on a saturated solver, TWO would rank that solver's tie block on
F̂ alone.

## 4. Statistic and decision

The primary statistic is the **IPW AUC**. The weight on an item is its cell population divided by
the number of items in that cell that carry both labels, using E2's cells. The unweighted AUC is
reported alongside it.

- **best** = the scalar with the highest IPW AUC, by point estimate.
- **diff** = AUC(TWO) − AUC(best).
- The 95% CI of diff comes from a paired, cell-stratified bootstrap (2000 draws, seed 20260928),
  with best held fixed.

| Outcome | Rule | Reading |
|---|---|---|
| **SUPPORTED** | diff ≥ **0.05** and CI lower bound > 0 | Two axes dominate. RQ2's deliverable is a two-component report `(P̂, F̂)` with an explicit decision rule |
| **INCONCLUSIVE** | diff ≥ 0.05, CI lower bound ≤ 0 | The margin is there but not resolved at this n |
| **REJECTED** | diff < 0.05 | RQ2 has a scalar answer. The combination-rule search resumes, scored against this non-circular instrument |
| **NOT_EVALUABLE** | fewer than 10 positives or 10 negatives | — |

Choosing best as the maximum of four slightly favours the scalars. That makes the test
conservative for H2, and it is accepted.

## 5. Sensitivity analyses (reported, no decision weight)

- **S1:** annotator 2 in place of annotator 1 on ex8 items.
- **S2:** `flagged_strict` items excluded. A failed substitution is a **common cause** of a gold
  reading on Q2 (so the item is a joint negative) and of F̂ ≈ 0. E2 deliberately over-samples
  these items, which would hand every F-containing candidate, TWO included, an edge. If the
  primary verdict does not survive S2, the report says the result is driven by construction
  failures.

## 6. Verification before lock

`e3_two_axis.py --self-test` uses synthetic joint labels and no annotator labels:

- A label equal to TWO's own ordering gives **SUPPORTED** (TWO 1.000, best scalar D 0.877).
- A label equal to F above its median gives **REJECTED** (F 1.000).
- A 5-positive label gives **NOT_EVALUABLE**.
- IPW AUC equals unweighted AUC to 1e-12 under unit weights.
