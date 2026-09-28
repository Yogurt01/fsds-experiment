# E1 — Repair-and-re-run: pre-registration

**Fixed 2026-09-28, before any E1 passage was scored.** Hash-locked in
`results/ex9_rq2_backlog/e1_prereg.LOCK.json` together with the arms file and both scripts.
`run_e1_rescore.py` refuses to run if any locked hash changes. Approved by the project lead:
the 22 repairable items, the neutral-deletion arm and the dual control sets.

## 1. Question

Tests **H1** of [`rq2_research_synthesis.md`](../synthesis/rq2_research_synthesis.md) §6 and resolves
**O3**. Rescan-flagged passages carry `prior_dependent` at 4–5× the base rate. Is that because the
residual gold *causes* solvers to answer gold, or do flagged items simply differ from unflagged ones
(more extractive passages, a different prior profile)?

**The design is within-item.** The same question, options, gold passage and solver prior are
re-scored with only the residual gold removed from the counterfactual passage. Item-level
confounders are therefore held fixed by construction. The one competing explanation a within-item
repair leaves open is **target dose**: repair writes *more* counterfactual-target mentions into
the passage. The neutral arm separates the two.

## 2. Items

Source: the 30 `flagged_strict` items of the committed ex7 rescan
(`residual_leakage_rescan_sciq.json`).

| Set | Ids | n | Treatment |
|---|---|---:|---|
| **Excluded — fragment-only** | 146, 209, 222, 522, 750, 814 | 6 | The only answering residual is a clause with no single surface form. Not mechanically repairable (synthesis §7) |
| **Excluded — compound-only** | 348 (`exo\|cuticle`), 752 (`non\|polar`) | 2 | The only answering residual is the gold fused inside a *different* word after a bound prefix. Rewriting it corrupts an unrelated term, which ex2's substituter avoided on purpose. Found when the residual spans were read, before any scoring |
| **Primary flagged** | 0, 25, 40, 57, 93, 178, 207, 258, 272, 404, 418, 426, 470, 473, 557, 628, 659, 716, 774, 805, 807, 824 | **22** | All three arms |

The committed labels give **the primary flagged items 42 pair-level `prior_dependent` labels**. The
two compound-only exclusions hold the other 2 of the 44 quoted at planning. The actual base is the
re-scored C labels (§5).

## 3. Arms

Residual spans are the rescan's R1–R3 hits (`exact`, `glued`, `morphological`,
`morphological_stem`) outside the inserted target. Every such span is rewritten, not only the
answering ones, so that no gold surface form survives. Overlapping hits collapse to the longest.

| Arm | Rewrite of each residual span | Purpose |
|---|---|---|
| **C** | none: the committed counterfactual passage, re-scored in this run | Baseline, in the same numeric environment as R and N |
| **R — repair** | → the counterfactual target, case-preserved (`_match_case`), uninflected: exactly ex2's substitution convention | What ex2 would have produced had it swept every form |
| **N — neutral** | → `substance` / `substances` (number from the residual). `this`/`these` is added only where no determiner stands, meaning after a preposition or at a sentence or heading start. A preceding `a`/`an` is corrected | Removes the gold **without** adding target mentions |

A glued residual after a free word (`called|oxidants`, item 0) is a lost space. The space is
restored in both arms.

**Why "substance" rather than "it".** The approved phrasing was "this substance" / "it", matched to
grammatical context. When the residual spans were read, "it" was ungrammatical wherever the
residual follows a modifier or determiner ("bipolar neuron", "the whole ecosystem", "new
technologies"), which is most of them. The head noun "substance(s)" keeps whatever determiner is
already there and adds "this/these" only when none is, which covers the "this substance" case.

**Known rough rewrites, recorded before scoring:**

- **Item 57:** the residual is the verb "melts" (a question-stem echo), so R reads "a substance
  boiling is called" and N reads "a substance substances is called".
- **Item 404:** the target is the partial-tier string "proteins acid", so R writes it 11 times.

Both are left in the primary analysis because the rule is mechanical. Items 40 and 57 (adjudicated
SPURIOUS in ex7) are dropped in a pre-specified sensitivity analysis.

**Post-conditions**, asserted by `repair_residuals.py` before the arms file is written:

- Every R and N passage rescans with `flagged_strict == False`. Result: 22/22 clean.
- Neither rewrite changes any control passage by a single byte.
- N contains no more target mentions than C.

## 4. Controls: two matched sets

In **every** unflagged exact-tier passage (711/711), the gold-form count equals the substitution
count, because the substituter rewrote every form there was. A flagged passage has more gold forms
than substitutions by definition. **No single control can match on both**, so each confound gets
its own set. Both are drawn from the eligible items that are not `flagged_any` and are on the same
tier (`exact`), matched greedily 1:1 by nearest neighbour on pool-SD-standardised covariates,
without replacement:

| Set | Matched on | Balance (SMD, matched → unmatched) |
|---|---|---|
| `control_dose` | passage length, `n_substitutions` (target mentions in C), mean P | length −0.003, n_subs 0.000, mean P +0.064 |
| `control_extract` | passage length, gold-form count in the original passage, mean P | length +0.022, gold forms +0.096, mean P −0.099 |

The two sets share one item (338). Mean P is pre-treatment (Setting A) and addresses O3's "prior
profile". The repair is a byte-identical no-op on every control, so **the control criterion is a
pipeline null check**: it catches nondeterminism or any pipeline effect not caused by the text.
Each set's baseline `prior_dependent` rate is also reported **descriptively** against the flagged
items (§6).

## 5. Scoring

`run_e1_rescore.py` calls ex2's `score_three_settings` and `build_record` unchanged: all four
KDA_SMALL encoders, one resident at a time, with the same truncation and classification as the
committed run. Only the Setting-C passage varies. Flagged items are scored under C, R and N;
controls under C and R.

- **Reproduction check:** the re-scored A, B and C (variant C) probabilities are compared with
  the committed ex2 file. Tolerance 1e-4; class disagreements are counted.
- **The baseline is the re-scored C**, not the committed labels, so any drift in numerics cannot
  masquerade as an effect.
- A `--limit 3` smoke run precedes the full run and writes to a separate `.smoke.json`.

## 6. Analysis and decision

**Unit:** a pair (item × solver). **Base:** pairs on the 22 primary items whose re-scored C class
is `prior_dependent`.

| Quantity | Definition |
|---|---|
| **R_change** (primary) | share of base pairs whose R class ≠ `prior_dependent`. Wilson 95% and item-cluster bootstrap 95% (2000 draws, seed 20260928) |
| N_change | the same under N |
| Control movement | for each control set, \|`prior_dependent` rate under R − under C\| |

**Decision:**

- **H1 SUPPORTED** iff **R_change ≥ 0.50** and **both control sets move ≤ 5 pp**.
- **H1 REJECTED** otherwise, with the failing condition named. If the controls move or R does not,
  the synthesis §4.4 enrichment must be restated as an association, which also weakens ex8 §B4b.

**Mechanism** (read only if H1 is supported):

| N_change | Reading |
|---|---|
| ≥ 0.50 | **gold removal**: the residual's presence drove the labels |
| < 0.25 | **target dose**: the effect needs the extra target mentions; removing gold alone does not flip |
| otherwise | **mixed** |

**Secondary, reported without decision weight:**

- per-solver and ensemble-level change rates;
- full 3×3 transition tables for R and N;
- mean Δp(gold | C) and Δp(target | C);
- sensitivity excluding SPURIOUS items 40 and 57;
- baseline `prior_dependent` rate of the flagged items against each control set (an association
  check on O3's confounding: similar rates would say matching on dose or extractiveness alone
  reproduces the enrichment).

## 7. What this cannot show

- **Semantic leaks are out of scope.** The rescan is lexical, so a leak the matchers miss stays
  in both arms (H4, unfunded).
- **N is not a perfect placebo.** "substance" can shift a solver's reading on its own. If N is
  near zero and R is high, the "target dose" reading assumes the neutral phrase is inert.
- **The within-item design shows causation for these 22 items.** It does not show that the
  corpus-level 6–12% artifact share is causal everywhere. That extrapolation remains an inference.
