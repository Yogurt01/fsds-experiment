# E3-exploratory — an un-gated pattern check, not E3

> **Exploratory, un-gated pattern check.** The pre-registered E3 was **not run**, because its
> precondition, the E2 gate, **FAILED** ([`e2_gate_result.md`](e2_gate_result.md)).
> **H2 and O4 remain open.** H2 and the two-axis rule were formulated after seeing ex8's results
> on **these same labels**, so a favourable pattern here would be expected even if H2 were false,
> and it confirms nothing. Only an unfavourable pattern would have been informative.

**2026-09-29.** Script: `code/ex9_rq2_backlog/e3_exploratory.py` (SHA-256 `fe5b1026…6e7e`, saved
01:11, before this run). Output: `results/ex9_rq2_backlog/e3_exploratory.json`. The script imports
E3's candidates, joint label, weights and statistics from `e3_two_axis.py`, unchanged. Its
configurations and reading rule were written in its header and checked in a counts-only mode
before the first AUC was computed. It was run before being committed, so its file hash is the
only record that the declaration predates the output.

## 1. Configuration

**X2** covers all 100 ex8 items. Q1 comes from annotator 1 on all of them. Q2 comes from annotator
1 on stratum A (55 items) and annotator 3 on strata B/C (45). Joint positive = Q1 DEPENDENT and Q2
reads the target: **24 positives and 76 negatives**. The statistic is IPW over the E2 cells, with
an effective sample size (Kish) of **45.8**. The 95% CI is a paired, cell-stratified bootstrap
(2000 draws) with best held fixed.

## 2. Results

AUCs are IPW / unweighted. "Margin" is TWO − the best scalar, on the IPW scale.

| Config | n (pos/neg) | TWO | D | F | D′ | KDA_cont | Margin [95% CI] | E3 rule, applied mechanically |
|---|---|---|---|---|---|---|---|---|
| **X2 (primary)** | 100 (24/76) | **0.731** / 0.736 | 0.672 / **0.755** | 0.515 / 0.561 | 0.486 / 0.521 | 0.457 / 0.528 | **+0.059 [−0.068, +0.189]** | INCONCLUSIVE |
| X3: annotator 3 conflict notes → not target | 100 (23/77) | 0.718 / 0.725 | 0.665 / 0.746 | 0.519 / 0.565 | 0.499 / 0.534 | 0.453 / 0.527 | +0.053 [−0.078, +0.186] | INCONCLUSIVE |
| X4: annotator 2's labels | 100 (14/86) | 0.628 / 0.688 | 0.578 / 0.689 | 0.449 / 0.493 | 0.399 / 0.439 | 0.382 / 0.502 | +0.050 [−0.115, +0.192] | REJECTED (margin 0.0498) |
| X5: excluding strict | 91 (22/69) | 0.720 / 0.715 | 0.659 / 0.740 | 0.514 / 0.543 | 0.493 / 0.507 | 0.451 / 0.543 | +0.061 [−0.073, +0.187] | INCONCLUSIVE |
| X1: stratum A only (descriptive) | 55 (10/45) | 0.709 | **0.767** | 0.582 | 0.567 | 0.636 | −0.058 [−0.207, +0.092] | REJECTED |

The best scalar is `D` in every configuration.

## 3. Reading

**Not a favourable pattern, even on the data that suggested H2.**

1. **TWO's lead over D exists only under IPW, and it reverses unweighted.** In X2, TWO beats D by
   +0.059 on the IPW scale, but D beats TWO unweighted (0.755 vs 0.736). IPW gives the 45 B/C
   items weights of about 12–26, and that is where the lead comes from. On stratum A alone (X1),
   D leads by 0.058. A margin that depends on how a few dozen heavily weighted items are counted
   is not a margin.
2. **Every bootstrap interval spans zero, by about ±0.13.** The one sensitivity that swaps raters
   (X4) lands just under the 0.05 bar, at +0.0498.
3. **The joint label is almost entirely a Q1 test.** On strata B/C, annotator 3 read every
   unflagged passage as stating the target (47/47 on the full sheet). So there, the joint label
   reduces to Q1. That is why the two candidates containing P, TWO and D, sit at 0.67–0.73,
   while everything without P (F, D′, KDA_cont) sits near or below 0.5. This repeats ex8's Q1
   result (D 0.697) rather than testing context-following.
4. **The conflict-note recoding (X3) and dropping strict items (X5) barely move anything.**
   Annotator 3's resolution bias, which failed the E2 gate, is not what drives this pattern.
   Only 4 B/C items carry a conflict note.

**What it suggests, without deciding anything:** on these labels, a two-axis conjunctive rule is
**not distinguishable from `D`**, the product form it was meant to improve on. Both owe their
edge to P, which is the component a Q1-dominated label rewards by construction.

## 4. Limits that travel with every number above

- **This reuses the data H2 was formed on.** A win is expected, so it confirms nothing. A loss
  or tie is weakly informative, and that is what this is.
- **Effective n ≈ 46**, with only 24 positives (14 under annotator 2).
- **Construct overlap.** Q1 approximates P, and TWO and D both contain P. Q2 shares a cause with
  F (failed substitutions). The joint label is not independent of the candidates' components.
- **Unverified Q2 labels on B/C.** They come from a rater whose Q2 reliability gate failed
  (κ 0.49 / 0.59).
- **Rater dependence.** Annotator 1 gives 24 positives and annotator 2 gives 14.
- **No Q1 on the enriched items.** The S1/S2 items, the ones that would have carried E2's new
  negatives, are absent.

## 5. Status

- The pre-registered E3 was **not run**. **H2 and O4 remain open**, and nothing here enters the
  §8 ledger as evidence.
- If the lead wants a note in the synthesis, the accurate one-liner is: *"An exploratory,
  un-gated pass on ex8's labels found the two-axis rule indistinguishable from D (IPW +0.059
  [−0.07, +0.19]; unweighted, D ahead). No support for H2 even on hypothesis-generating data."*
