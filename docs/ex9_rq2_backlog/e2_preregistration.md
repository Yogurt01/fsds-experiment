# E2 — AI-free Q2 annotation block: pre-registration

**Fixed 2026-09-28, before the sheets were issued and before any E2 label existed.** Hash-locked
in `results/ex9_rq2_backlog/e2_e3_prereg.LOCK.json` with `e2_analysis.py`. The sheets themselves
are hash-locked in `results/ex9_rq2_backlog/e2/e2_sheets.LOCK.json`.

## 1. Purpose

Attacks **O1** of [`rq2_research_synthesis.md`](../synthesis/rq2_research_synthesis.md). Q2, the
only non-circular context-following instrument, has **5** negatives: passages a human reads as
still stating the gold answer. E2 enlarges that class by over-sampling the rescan-flagged items.
It also gives every ex8 Q1 item a Q2 label, so E3 has a joint-label population. **E3 runs only
if E2's gate passes.**

## 2. Annotator and protocol

- One new annotator (annotator 3), **no AI tool of any kind**, translation included:
  [`E2_ANNOTATOR_GUIDE.md`](E2_ANNOTATOR_GUIDE.md).
- The **Q2 sheet is completed and returned before the Q1 sheet is issued**, on a different day.
  Q1 shows the gold answer.
- The blindness rules are ex8's: no score, class, tier, flag or stratum in either sheet, and Q2
  withholds the gold answer. The same columns and header text are used, plus one AI-free line.

## 3. Sample: `build_e2_sheets.py`, seeds 20260928 / 29 / 30

**Q2 sheet, 121 rows, in priority order.** Only row order encodes priority:

| Block | Rows | Content | Role |
|---|---|---|---|
| O | 1–20 | All 7 `flagged_strict` ex8 Q2 items, including the 5 known gold readings, plus 13 seeded-random other ex8 Q2 items | Reliability against annotators 1 and 2 |
| S1 | 21–43 | The 23 `flagged_strict` items not in ex8 Q2 | Negative class |
| S2 | 44–78 | 35 seeded-random items from `flagged_any \ strict` not already on the sheet | Negative class |
| BC | 79–121 | The 43 ex8 Q1 stratum-B/C items not already on the sheet | E3's joint-label population |

**Q1 sheet, 70 rows:**

| Block | Rows | Content |
|---|---|---|
| O1 | 1–15 | Seeded random from the ex8 Q1 double block |
| S1 | 16–36 | The 21 S1 items without an ex8 Q1 rating |
| S2 | 37–70 | The 34 S2 items without one |

**IPW cells.** The cells are flag class (`strict` / `any_not_strict` / `unflagged`) × ex8 stratum
(A/B/C). Together they partition the 860 eligible items, and the manifest records the population
of each cell. Selection inside every cell is either complete or seeded-random, so a cell's
labelled fraction is its inclusion probability. Fractions are computed from the returned sheets,
so an early stop is reweighted correctly. A cell with no labels is excluded, never imputed.

## 4. Gate (`e2_analysis.py`)

| | Criterion |
|---|---|
| (i) | **Negatives ≥ 20**: items annotator 3 reads as stating the **gold** option, counted **unweighted** on the E2 Q2 sheet. The synthesis wrote "≥ 20 after weighting", which is ambiguous because an IPW-weighted quantity is a rate, not a count. The count is fixed as unweighted here, and the population rate is reported separately |
| (ii) | **Q2 κ ≥ 0.70** (five labels a–d/none, ex8's convention) on block O, **against annotator 1 and against annotator 2** |

The gate is **PASSED iff (i) and (ii)**. As with ex8, the script computes it and the project lead
records the decision. If it fails, E3 is not run, and the report says the instrument could not be
built.

**Expected yield, stated before labelling.** Of the 30 strict items, 16 were adjudicated CONFIRMED
in ex7 (one unverified reading), and 5/7 strict items in ex8 Q2 read gold. The expected total is
about 16–22 from the strict items plus a few from S2. **Criterion (i) is genuinely at risk**; that
is the reason S2 is on the sheet.

**Reported without decision weight:**

- **Binary reads-gold κ** on block O. Letter-level κ can be inflated by the spread of option
  letters.
- **Reads-gold rate by flag class.** On strict items this is the rescan's precision, measured by
  a new human. On unflagged items it is the rate of leaks no lexical matcher sees, the first
  direct estimate for H4.
- **IPW population reads-gold rate** over the 860 items, with a cell-stratified bootstrap 95% CI
  (2000 draws, seed 20260928).
- **Annotator 3's Q1 κ** against annotators 1 and 2 on block O1, once the Q1 sheet is back.
  There is no gate, because ex8's Q1 gate has passed. It quantifies how annotator 3's Q1 labels
  mix with annotator 1's inside E3.

## 5. Verification before lock

`e2_analysis.py --self-test` builds synthetic filled sheets from the committed records. It checks
that the gate PASSES with 26 negatives and agreement, and FAILS both with 5 negatives and with
overlap disagreement (κ −0.23). It also checks that the IPW rate recovers the known strict share
exactly (30/860 over covered cells).
