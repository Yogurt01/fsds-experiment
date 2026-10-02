# E2b — Gate result: FAILED

**2026-10-02.** Pre-registration: [`e2b_preregistration.md`](e2b_preregistration.md) (locked in
`e2b_prereg.LOCK.json`, commit `11a0fc1`; see the issue-before-commit deviation in
[`e2b_deviation_issue_before_commit.md`](e2b_deviation_issue_before_commit.md)).
Analysis: `e2b_analysis.py`, unchanged. Output: `results/ex9_rq2_backlog/e2b_analysis.json`.

## 1. Return integrity (the safeguard promised in the deviation record)

| File | SHA-256 | Saved in repo | Check |
|---|---|---|---|
| `e2b/e2b_q2_sheet.annotator4.csv` (completed 2026-09-30, per the PI) | `f446c076…e0c0` | 2026-10-02 10:23 | **PASS** |
| `e2b/e2b_q1_sheet.annotator4.csv` (completed 2026-10-02, per the PI) | `772cf3c2…34d5` | 2026-10-02 10:23 | **PASS** |

**What PASS means for both files:**

- The `#` header, the columns, the row order and every frozen column (`item_id`, question,
  options, passage, and `gold_answer` on Q1) are byte-identical to the issued sheets. The issued
  sheets still match `e2b_sheets.LOCK.json`, so annotator 4 worked on the locked content.
- **Q2:** 156 of 156 rows have a valid `stated_answer` and `conflict`.
- **Q1:** 103 rows are rated 1–4. Two are marked `unusable` (418, 587), and none is both rated
  and unusable.
- Items 418 and 587 both have duplicate options. Amendment 1's text-equivalence rule covers
  them. 587 arrived with block S3, after amendment 1 was written.
- The annotator wrote `unsure` notes on 44 Q2 rows and 19 Q1 rows, as the guide allows.

## 2. Gate

| Criterion | Required | Result | Pass |
|---|---|---|---|
| (i) Reads-gold negatives, unweighted | ≥ 20 | **14** | ❌ |
| (ii) Q2 κ on block O vs annotator 1 | ≥ 0.70 | **0.912** (19/20) | ✅ |
| (ii) Q2 κ on block O vs annotator 2 | ≥ 0.70 | **0.825** (18/20) | ✅ |

**E2b gate FAILED on criterion (i).** As pre-registered, **E3 stays blocked**. `e3_after_e2b.py`
refused to run ("E2b gate is FAILED") and wrote no output. **O1 is unresolved after two
attempts.**

The 14 negatives are items 0, 25, 178, 222, 343, 418, 426, 470, 473, 628, 716, 805, 814 and 824.
Reading counts: target 139, gold 14, none 3. Binary reads-gold κ is 1.000 against annotator 1 and
0.857 against annotator 2.

## 3. Secondary results (no decision weight)

| Flag class | Reads gold | Wilson 95% | `conflict = yes` | Wilson 95% |
|---|---:|---|---:|---|
| `flagged_strict` | **13 / 30** | [0.274, 0.608] | 20 / 30 | [0.488, 0.808] |
| `any_not_strict` | 1 / 79 | [0.002, 0.068] | **69 / 79** | [0.782, 0.930] |
| unflagged | 0 / 47 | [0.000, 0.076] | 3 / 47 | [0.022, 0.172] |

- **IPW population reads-gold rate:** 1.6% [1.0, 2.2] of the 860 items.
- **E2 vs E2b on the 121 shared rows:** 105 rows read target by both annotator 3 (canonical) and
  annotator 4. On 9 rows annotator 4 reads gold where annotator 3 read target. 4 rows are gold for
  both.
  - Of annotator 3's 38 "two answers" rows, annotator 4 flagged **37** as `conflict = yes`.
- **Annotator 4's Q1 calibration on block O1** (15 items): collapsed binary κ **−0.098** against
  both annotator 1 and annotator 2, with raw agreement 0.80. Quadratic-weighted ordinal κ is 0.48
  and 0.55.
  - Annotator 4 rated 87 of 103 items 3–4 and only 16 as DEPENDENT, so the binary margins are
    near-degenerate.
  - E3 is not run, so this carries no consequence here. It would have affected E3's joint label.

## 4. What it means

1. **The instrument now works; the phenomenon it counts is too rare.** With the tie-break rule
   stated, a new AI-free rater agrees with ex8's raters at κ 0.82–0.91. E2's failure was a
   protocol defect, and E2b fixed it. What fails is the count.
2. **The ≥ 20 threshold sits at or beyond the corpus's supply.**
   - The IPW estimate implies about **14 gold-reading passages among all 860** (95% range ≈ 9–19).
   - They occur almost only where the rescan finds gold in the answering sentence: 13 of the 30
     strict items, 1 of the 79 other flagged items, none of the unflagged ones.
   - Labelling the whole corpus would therefore very likely still fall short of 20. **More
     annotation of SciQ cannot close O1 as specified.**
3. **The stated negatives agree across raters on the ex8 core:** 0, 25, 716 and 805, plus 222 for
   annotator 4. Two annotators applying the clarified rule, annotator 3 post hoc and annotator 4
   independently, found 12 and 14.
4. **`conflict` is the high-yield, reliable signal.**
   - It fires on 89 of 109 flagged items and 3 of 47 unflagged.
   - It reproduces annotator 3's independent "two answers" judgements on 37 of 38 rows.
   - A future instrument that treats `conflict` (or "states gold anywhere") as the negative class
     would have the sample size Q2 lacks. That would need its **own** pre-registration and an
     independent overlap check, because `conflict` was not part of E2b's gate.

## 5. Status

- **E2b gate FAILED** (14 < 20). **E3 remains formally blocked.**
- **O1 is unresolved after two attempts** (E2 and E2b).
- **H2 / O4 remain open.** The only evidence is the exploratory pass (`e3_exploratory.md`), which
  gave no support.
