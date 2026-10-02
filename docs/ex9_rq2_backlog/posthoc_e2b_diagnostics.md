# Post-hoc diagnostics on E2b's labels (D1, D3, D2, X1)

> **Post-hoc, exploratory, not pre-registered, not gated.** Declared in the header of
> `code/ex9_rq2_backlog/posthoc_e2b_diagnostics.py` on 2026-10-02, after the E2b gate FAILED and
> after that result was committed. **Nothing here alters any verdict:** E2 FAILED, E2b FAILED, E3
> blocked, H2 / O4 / O1 open. Committed data only; no annotation, no inference.

Labels: annotator 4's E2b Q2 sheet (SHA-256 `f446c076…`, asserted by the script), scored with
amendment 1. Outputs: `results/ex9_rq2_backlog/posthoc_e2b_{D1,D3,D2,X1}.json`. Each check that has
a published counterpart reproduced it exactly before computing anything new.

## D1 — How solvers behave on human-confirmed leaks

Share of `prior_dependent` labels (Wilson 95%) in four groups:

| Solver | **G1**: human reads gold (n = 14) | **G2**: strict, human reads target (17) | G3a: unflagged, human reads target (45) | G3b: all unflagged (751) |
|---|---|---|---|---|
| mpnet-base | **0.79** [0.52, 0.92] | 0.12 [0.03, 0.34] | 0.00 [0.00, 0.08] | 0.07 [0.05, 0.09] |
| albert-xlarge-v2 | 0.57 [0.33, 0.79] | 0.35 [0.17, 0.59] | 0.20 [0.11, 0.34] | 0.17 [0.14, 0.20] |
| scibert-uncased | 0.36 [0.16, 0.61] | 0.24 [0.10, 0.47] | 0.18 [0.09, 0.31] | 0.15 [0.13, 0.18] |
| t5-small-ssm-nq | 0.64 [0.39, 0.84] | 0.53 [0.31, 0.74] | 0.29 [0.18, 0.43] | 0.31 [0.28, 0.34] |
| **Ensemble** | **0.64** [0.39, 0.84] | 0.29 [0.13, 0.53] | 0.09 [0.04, 0.21] | 0.12 [0.09, 0.14] |
| Qwen3-4B | 0.86 [0.60, 0.96] | 0.53 [0.31, 0.74] | 0.62 [0.48, 0.75] | 0.60 [0.56, 0.63] |

**Human-confirmed artifact share** (share of all corpus `prior_dependent` labels that sit on G1):

| Level | Share |
|---|---|
| Encoder pairs | 33 / 662 = **5.0%** |
| Ensemble | 9 / 115 = **7.8%** |
| Qwen3-4B | 12 / 518 = 2.3% |

The lexical, corpus-level figure was 6.0–8.2% pair-level and 8.7–12.2% ensemble.

**Takeaways:**

- On the passages people confirm still state gold, the ensemble labels 64% `prior_dependent`,
  more than 5 times the unflagged base rate. In most of those cases the solvers are **reading
  correctly**.
- The human-confirmed artifact share is somewhat **below** the lexical estimate, because the
  lexical flag over-counts (see D3).
- **G2 sits between G1 and the base rate (29%).** Strict-flagged passages that a person resolves
  to the target still lift `prior_dependent`. A surviving gold mention outside the answering
  sentence appears to pull solvers even when it does not change the human reading.
- G3a matches G3b, so E2b's unflagged sample is representative.

## D3 — Which lexical signals predict what people see

Counts are reads gold / conflict = yes / n:

| Feature | | | |
|---|---|---|---|
| Flag class | strict 13 / 20 / 30 | non-strict 1 / 69 / 79 | unflagged 0 / 3 / 47 |
| E1 repair class (strict items) | repairable 11 / 19 / 22 | fragment-only 2 / 1 / 6 | compound-only 0 / 0 / 2 |
| Substitution tier | exact 11 / 89 / 146 | partial 3 / 2 / 8 | morphological 0 / 1 / 2 |

Single-feature rules. These are pre-listed only; none was searched for or tuned.

| Rule → target | Precision | Recall | TP / FP / FN |
|---|---:|---:|---|
| `flagged_strict` → reads gold | 0.43 | **0.93** | 13 / 17 / 1 |
| strict & E1-repairable → reads gold | **0.50** | 0.79 | 11 / 11 / 3 |
| strict & morphological → reads gold | 0.48 | 0.71 | 10 / 11 / 4 |
| `flagged_any` → reads gold | 0.13 | 1.00 | 14 / 95 / 0 |
| `flagged_any` → conflict | **0.82** | **0.97** | 89 / 20 / 3 |
| `flagged_strict` → conflict | 0.67 | 0.22 | 20 / 10 / 72 |

**Takeaways:**

- **The strict lexical flag is close to a necessary condition for a gold reading.** It misses only
  item 343. It is far from sufficient: about half of the strict flags are passages a person
  resolves to the target.
- **`flagged_any` is a good automatic proxy for human-perceived conflict** (P 0.82, R 0.97). Only
  3 of the 47 unflagged passages drew a conflict.
- Leaks that lexical matching can't see (H4) do not show up. Unflagged passages give 0 gold
  readings and 3 conflicts.

## D2 — Cleaner prior-override rate

Definition (ex8's): pairs of (passage a person reads as the **target** × solver) whose
Setting-C class is `prior_dependent`.

| | Override | Rate | 95% CI |
|---|---|---:|---|
| **Reproduction**: ex8, annotator 1 | 40 / 200 | 20.0% | [15.0, 26.1] ✅ exact |
| **E2b, encoders, corpus-weighted** | 133 / 556 pairs | **19.0%** | **[13.3, 25.7]** (cell-stratified bootstrap) |
| E2b, encoders, unweighted (sample is enriched) | 133 / 556 | 23.9% | [20.6, 27.6] (Wilson, ignores clustering) |
| mpnet, IPW | 7 / 139 | 0.9% | — |
| scibert, IPW | 30 / 139 | 21.1% | — |
| albert, IPW | 41 / 139 | 24.3% | — |
| t5-small-ssm-nq, IPW | 55 / 139 | 29.7% | — |
| **Qwen3-4B, IPW** | 83 / 139 | **61.1%** | — |
| By flag class (unweighted) | strict 30.9%, non-strict 26.6%, unflagged 16.7% | | |

**Takeaways:**

- **The 20% prior-override finding replicates** with a third rater, three times the sample and
  population weighting: 19.0% [13.3, 25.7]. The solver ordering is unchanged, with mpnet lowest
  and t5 highest among the encoders.
- **The saturated LLM overrides a human-confirmed counterfactual on 61% of passages.** This is
  the strongest single number for RQ2's premise: at LLM scale, the prior defeats the context most
  of the time.
- Override is higher on flagged passages that people still resolve to the target (27–31%,
  against 17% unflagged). This matches D1's G2: residual gold elsewhere in the passage pulls
  solvers.

## X1 — Separating "states gold" from "states target" (exploratory)

> **Built-in bias:** a failed substitution makes a person read gold **and** pushes F toward 0. F,
> D and D′ are therefore advantaged by construction on this axis. Positive class = reads target,
> as in ex8.

| Metric | Reproduction: ex8 (annotator 1, 50 / 5) | **E2b, unweighted (139 / 14)** [boot 95%] | **E2b, corpus-weighted** [boot 95%] |
|---|---:|---|---|
| F | 0.964 ✅ | **0.897** [0.835, 0.951] | **0.927** [0.854, 0.980] |
| D′ | 0.944 | 0.878 [0.813, 0.937] | 0.872 [0.774, 0.951] |
| D | 0.868 ✅ | 0.855 [0.786, 0.918] | 0.854 [0.756, 0.942] |
| KDA_cont | 0.072 ✅ | **0.487** [0.324, 0.626] | **0.472** [0.302, 0.617] |

The sensitivity check excluding strict items leaves **1 negative** (item 343), so its AUCs are not
interpretable. Three `none` readings (127, 571, 611) are excluded.

**Takeaways:**

- With almost three times as many negatives, F still separates the two readings well (0.90–0.93),
  but the common-cause bias means this cannot be read as "F measures context-following".
- **KDA_cont's 0.072 in ex8 was a sampling artifact.** Ex8's Q2 sample was stratum A, chosen for
  maximal disagreement between KDA_cont and F. On E2b's broader sample KDA_cont is at chance
  (0.47–0.49). It is uninformative on this axis, not anti-informative. That corrects ex8's
  "inversion" headline.
- The bias cannot be tested here: almost every gold reading is a strict-flagged passage, so the
  sensitivity check has no negatives left.

## Summary

| | Finding | Status |
|---|---|---|
| D1 | Human-confirmed leaks carry `prior_dependent` at about 5× the base rate. The human-confirmed artifact share is 5.0% pair-level and 7.8% ensemble, slightly below the lexical estimate | descriptive |
| D3 | The strict flag catches 13/14 gold readings at 0.43 precision. `flagged_any` predicts human conflict (P 0.82, R 0.97). No sign of leaks lexical matching misses | descriptive |
| D2 | The prior-override rate replicates at **19.0% [13.3, 25.7]**. Qwen3-4B overrides **61%** | descriptive |
| X1 | F 0.93, D 0.85, KDA_cont at chance. Ex8's KDA_cont inversion was a stratum-A sampling artifact. F's lead is confounded by construction | exploratory |
