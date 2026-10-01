# E2b — Q2 negative-class block with an explicit tie-break rule: pre-registration

**Fixed 2026-09-29, before the E2b sheets were issued and before any E2b label existed.**
Hash-locked in `results/ex9_rq2_backlog/e2b_prereg.LOCK.json` together with the guide, the sheet
builder, the analysis, the E3 amendment-2 runner and the scripts they import. The sheets
themselves are locked in `results/ex9_rq2_backlog/e2b/e2b_sheets.LOCK.json`.
**E3 stays blocked until E2b's gate passes.** The canonical E2 result is FAILED.

## 1. Why E2b exists

E2's gate FAILED ([`e2_gate_result.md`](e2_gate_result.md)): 4 negatives, and κ 0.49 / 0.59 on the
overlap block. Every overlap disagreement was a passage the rater noted as stating two answers
and resolved toward the edited sentence. The E2 guide never said which of two stated answers
governs. E2b keeps E2's aim (**O1**: enlarge Q2's negative class) and its gate, and changes two
things only:

1. **The tie-break rule is stated explicitly.**
2. **Conflict is recorded in its own column**, so it is never forced into the answer.

E2's failure, its audit files and annotator 3's post-hoc reconciled relabelling (option A,
[`e2_reconciliation_protocol.md`](e2_reconciliation_protocol.md)) remain on the record. E2b does
not replace them.

## 2. Rater

- **Annotator 4.** New, and has never seen any ex8, E2 or E2b sheet, result or debrief.
- **No AI or machine-translation tool of any kind**, attested in writing when each sheet is
  returned.
- Annotator 3 is **not eligible**. After the debrief they know which items were disputed and how
  annotators 1 and 2 answered them.

## 3. Labels

| Field | Values | Rule |
|---|---|---|
| `stated_answer` | `a` / `b` / `c` / `d` / `none` | **The answering sentence governs.** Find the sentence that directly answers the question. The option *that sentence* states is the answer, even if a heading, a title or another sentence states a different one. If no single sentence directly answers the question, `none` |
| **`conflict`** | `yes` / `no` | `yes` if **any other part of the passage** (heading, title, another sentence) states or clearly implies a **different option** from `stated_answer`. Otherwise `no`. Required on every row, including `none` rows |

This is the rule annotators 1 and 2 applied implicitly in ex8. In annotator 1's words on item
805: "the direct statement answering the question". Making it explicit is what lets E2b's κ
against them be read as agreement on a shared rule.

## 4. Sample (`build_e2b_sheets.py`, S3 seed 20261001)

**Q2 sheet, 156 rows**, in the order below. Only row order encodes priority. Rows 1–121 are
byte-identical to the issued E2 Q2 sheet in every frozen column, which the builder verifies
against `e2_sheets.LOCK.json`.

| Block | Rows | Content |
|---|---|---|
| O | 1–20 | E2's overlap block, double-rated with ex8 annotators 1 and 2 (the gate) |
| S1 | 21–43 | the 23 `flagged_strict` items not in ex8 Q2 |
| S2 | 44–78 | E2's 35 `flagged_any \ strict` items |
| BC | 79–121 | the 43 ex8 Q1 stratum-B/C items |
| **S3** | **122–156** | **all 35 remaining `flagged_any \ strict` items (approved)**. Two of them, 235 and 869, are ex8 stratum-A items |

**Q1 sheet, 105 rows.** Issued only after the Q2 sheet is returned, on a different day.

| Block | Rows | Content |
|---|---|---|
| O1 | 1–15 | E2's Q1 calibration block |
| S1 | 16–36 | S1 items without an ex8 Q1 rating |
| S2 | 37–70 | S2 items without one |
| **S3** | **71–105** | **the 35 S3 items (approved)** |

The IPW cells and populations are E2's: flag class × ex8 stratum over the 860 items. Fractions
are computed from what is actually labelled.

## 5. Gate (`e2b_analysis.py`, E2's thresholds unchanged)

| | Criterion |
|---|---|
| (i) | **Reads-gold negatives ≥ 20**, unweighted: rows where annotator 4's `stated_answer` is the gold option (amendment 1's duplicate-option rule applies) |
| (ii) | **Q2 κ ≥ 0.70** on block O (five labels, ex8 convention) **against annotator 1 and against annotator 2** |

**PASSED iff (i) and (ii).** The gate is computed by `e2_analysis.analyse`, unchanged. `conflict`
never enters it. The project lead records the decision. **PASSED → E3 is unblocked. FAILED →
E3 stays blocked**, and O1 is reported as unresolved after two attempts.

**Reported without decision weight:**

- Binary reads-gold κ on block O.
- **`conflict` rate by flag class**, with Wilson CIs. For comparison, annotator 3's notes gave
  38 of 74 flagged rows and 0 of 47 unflagged on the E2 sheet.
- Reads-gold rate by flag class.
- IPW population reads-gold rate, with a cell-stratified bootstrap CI.
- On the 121 shared rows: annotator 3 (canonical E2) against annotator 4 verdicts, and annotator
  3's "two answers" notes against annotator 4's `conflict`. Descriptive only.

## 6. Expected yield, stated before labelling

- The rescan finds gold **in the answering sentence** on 30 items (`flagged_strict`). Of the 7
  strict items in ex8's Q2 sample, annotator 1 read 5 as gold and annotator 2 read 4.
- If that rate holds on the other 23, criterion (i) lands at about 20 from strict items alone.
  S3 adds 35 `any_not_strict` items; ex8 found none of its 6 such items read as gold. So **(i)
  is still at risk**, and the report will say so whichever way it lands.
- `conflict` does not count toward (i).

## 7. Amendment 2 to E3 (runner `e3_after_e2b.py`, locked with this file)

If E2b's gate passes, E3 runs **as pre-registered** ([`e3_preregistration.md`](e3_preregistration.md)),
with these changes only:

1. **Label source.** Wherever E3 says "annotator 3 (E2)", read **annotator 4 (E2b)**. Ex8
   annotator 1 remains primary on ex8 items, including 235 and 869.
2. **The gate check reads `e2b_analysis.json`.** The runner refuses otherwise.
3. **New secondary analysis, because the exploratory pass has already seen part of the data.**
   It already ran on the 100 ex8 items (`e3_exploratory.md`), so E3's verdict is also reported
   on the **88 S1 ∪ S2 ∪ S3 items outside the ex8 set**, the ones that pass never touched. This
   carries no decision weight and sits alongside the primary verdict.

With both E2b sheets complete, E3's joint population is **188 items**: 100 ex8 and 88 new.

## 8. Verification before lock

- **`build_e2b_sheets.py`:** rows 1–121 of the Q2 sheet match E2 in every frozen column, and
  the first 70 Q1 rows match E2's Q1 sheet. S3 is identical on both sheets. Every annotator field
  is blank. The E2 sheet lock was verified at build time.
- **`e2b_analysis.py --self-test`:** the gate passes with every strict item read as gold (28
  negatives, κ 1.0 with the overlap copied from annotator 1) and fails with only the 5 overlap
  golds. The conflict tally is 30/30 on strict rows, and the 121 shared rows are found.
- **`e3_after_e2b.py --self-test`:** joint population 188, unexplored subset 88, label sources
  split 55 / 45 / 88.
