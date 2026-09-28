# E1 — Repair-and-re-run: results

**Status: done. Pre-registered verdict: H1 REJECTED.** R_change = **20/42 = 0.476**, against a bar
of 0.50. The shortfall is one pair: 21/42 would have passed. Pre-registration:
[`e1_preregistration.md`](e1_preregistration.md), locked in `results/ex9_rq2_backlog/e1_prereg.LOCK.json`
before any passage was scored, and verified by the script at run time.

| | |
|---|---|
| Scripts | `code/ex9_rq2_backlog/repair_residuals.py`, `run_e1_rescore.py` |
| Outputs | `results/ex9_rq2_backlog/e1_arms.json`, `e1_rescore.json`, `e1_rescore.log` (smoke run: `*.smoke.*`) |
| Scale | 22 flagged items × {C, R, N} + 2 × 22 controls × {C, R} = 154 passages × 4 encoders, 310 s on the local RTX 3050 |

## 1. The run reproduces ex2 exactly

The re-scored Settings A, B and C match the committed ex2 probabilities with a **maximum
absolute difference of 0.0** on all 264 (item, solver) pairs. The re-scored C labels disagree
with the committed labels on **0 of 264** pairs, so the baseline equals the published labels.

Both control sets moved **0 pp**, with no class change on any of their 176 pairs. That is
expected, because the repair is a byte-identical no-op on them. It confirms that nothing in the
pipeline moves labels on its own.

## 2. Primary result

Base: the 42 pair-level `prior_dependent` labels on the 22 primary flagged items.

| Arm | Changed class | Rate | Wilson 95% | Item-cluster bootstrap 95% | → `context_dependent` | → `unstable_other` |
|---|---:|---:|---|---|---:|---:|
| **R — repair** | **20 / 42** | **0.476** | [0.334, 0.623] | [0.294, 0.625] | 18 | 2 |
| **N — neutral** | 16 / 42 | 0.381 | [0.250, 0.532] | [0.233, 0.520] | 11 | 5 |

| Condition | Result | Pass |
|---|---|---|
| R_change ≥ 0.50 | 0.476 | ❌ |
| each control set moves ≤ 5 pp | 0.0 / 0.0 | ✅ |

**H1 REJECTED** by the pre-registered rule. The mechanism reading applies only when H1 is
supported, so it is not reported as a result. For reference, N_change = 0.381 would have fallen
in the "mixed" band.

## 3. What the numbers do and do not say

The rule is binary, and the verdict stands. It is a near miss, though, and the result is neither
"the leak does nothing" nor "the enrichment is confounded". Four observations, none of which
carries decision weight:

1. **Repair roughly halves the flagged items' excess, but does not remove it.** The pair-level
   `prior_dependent` rate falls from **47.7%** (42/88) to **28.4%** under R (25/88, counting 3
   pairs that moved the other way). Both matched control sets sit at **13.6%** (12/88).
2. **Matching on dose or extractiveness does not reproduce the enrichment.** The two confounds
   named in O3 are target-mention count and gold repetition. Controls matched on either, plus
   length and prior, show 13.6% `prior_dependent` against the flagged items' 47.7%. This is an
   association check, not a causal one, but it counts against those two specific confounders.
3. **Removing the gold without adding target mentions does most of the work.** N flips 16 pairs
   and R flips 20. So most of R's effect does not need extra target mentions. As a crude estimate
   of edit noise, the same edits flip 5 of 39 (R) and 4 of 39 (N) `context_dependent` pairs,
   about 10–13%. The flip rate on `prior_dependent` pairs is three to four times that.
4. **The effect is concentrated in the encoders that read the passage.**

   | Solver | R changed / base | N changed / base |
   |---|---:|---:|
   | mpnet-base | **9 / 11** | 6 / 11 |
   | albert-xlarge-v2 | 5 / 10 | 3 / 10 |
   | scibert-uncased | 3 / 8 | 4 / 8 |
   | **t5-small-ssm-nq** | **3 / 13** | 3 / 13 |
   | ensemble | 5 / 10 | 5 / 10 |

   The closed-book NQ-finetuned T5 holds 13 of the 42 base pairs and flips only 3. That is the
   solver ex8 found overrides a human-confirmed counterfactual 40% of the time. Its
   `prior_dependent` labels on flagged items are mostly its prior, not the leak. On mpnet the
   repair flips 82%.

**Sensitivity analysis (pre-specified, no decision weight):** excluding the two SPURIOUS items
(40, 57) gives R = 20/40 = **0.500**, exactly at the bar. The rule does not change on a
sensitivity analysis, and the verdict stays REJECTED.

Mean shifts over all 88 flagged pairs: under R, p(gold | C) −0.119 and p(target | C) +0.086;
under N, −0.101 and +0.052.

## 4. What changes

- **Synthesis §4.4 and ex8 §B4b.** The pre-registered consequence of rejection applies. The
  4–5× enrichment and the ~30% in-sample / 6–12% corpus artifact share are restated as
  **associations**. They cannot be called causal on this evidence. The honest summary is:
  *residual gold accounts for part of the enrichment. Repairing it flips about half the affected
  labels, and a solver whose labels are prior-driven (t5) barely responds.*
- **H1 is recorded as REJECTED (near miss)**, not SUPPORTED. The ledger entry "confounding not
  excluded (O3)" gains one piece of association evidence: controls matched on dose or
  extractiveness sit at the base rate.
- **The artifact share becomes a mixture, not a single mechanism.** On a leaking item, a
  `prior_dependent` label can come from the leak (mpnet-like solvers) or from the solver's prior
  (t5), and the two are separable only per solver. Any corrected estimator that simply drops
  flagged items therefore over-corrects for prior-driven solvers.
- **No committed estimator or figure changes.** E1 re-scored 154 passages and touched no
  committed result.

## 5. Limits

- n = 42 pairs on 22 items. The CI on R_change spans roughly 0.29–0.63, so a true rate either
  side of 0.50 is compatible with the data.
- The repair is lexical. Semantic residuals (H4) survive in both arms, which would bias R_change
  **downward**.
- N is not an inert placebo. "substance" is itself a content word.
- The within-item effect is shown for these 22 items only.
