# E2 option A — reconciled relabelling by annotator 3 (post-hoc sensitivity)

> **Post-hoc sensitivity analysis. Not a gate.** The E2 gate verdict is **FAILED** on the
> canonical sheet ([`e2_gate_result.md`](e2_gate_result.md)), and it stands. **E3 stays blocked.**
> Nothing here replaces `e2_q2_sheet.annotator3.csv`, the audit files, or `e2_analysis.json`.

## 1. Rows to relabel

The rows are selected by one mechanical rule: **annotator 3's own `notes` begins with "two
answers"**. No other judgement enters. That gives 38 rows. Row 14 (item 222, labelled `none`)
has a note that does not begin with "two answers" and is not included.

| Sheet row | Item | Current answer | | Sheet row | Item | Current answer |
|---:|---:|:-:|---|---:|---:|:-:|
| 7 | 146 | a | | 44 | 431 | c |
| 8 | 0 | a | | 45 | 442 | b |
| 10 | 25 | a | | 46 | 140 | b |
| 11 | 63 | b | | 54 | 213 | b |
| 12 | 774 | a | | 55 | 840 | b |
| 13 | 692 | a | | 57 | 87 | a |
| 15 | 805 | c | | 58 | 584 | c |
| 16 | 716 | a | | 59 | 791 | a |
| 20 | 363 | a | | 60 | 393 | a |
| 24 | 426 | a | | 64 | 191 | b |
| 25 | 178 | a | | 65 | 823 | a |
| 26 | 258 | b | | 66 | 343 | b |
| 27 | 824 | a | | 68 | 302 | a |
| 28 | 404 | b | | 71 | 863 | a |
| 33 | 418 | a | | 73 | 535 | b |
| 37 | 473 | a | | 75 | 755 | a |
| 38 | 557 | d | | 78 | 409 | a |
| 41 | 207 | a | | 79 | 724 | b |
| | | | | 82 | 715 | a |
| | | | | 102 | 609 | b |

## 2. What annotator 3 receives

**File:** `results/ex9_rq2_backlog/e2/e2_q2_reconcile_worksheet.csv`, 38 rows, SHA-256
`e28d72f5…c1fb` at issue. Built by `code/ex9_rq2_backlog/e2_reconcile.py --build-worksheet`.

| Column | Contents | Editable |
|---|---|---|
| `sheet_row`, `item_id`, `question`, `option_a`–`option_d`, `passage` | as on the E2 sheet (counterfactual passage, no gold) | no |
| `original_answer`, `original_notes` | annotator 3's own canonical answer and note | no |
| **`reconciled_answer`** | `a` / `b` / `c` / `d` / `none`, **required on every row**, and may equal `original_answer` | **yes** |
| `reconcile_notes` | optional free text | yes |

**The rule, printed in the worksheet header and the only one to be applied:**

> Find the sentence that directly answers the question. The option **that** sentence states is
> the answer, even if a heading, a title or a later sentence states a different one. If no
> single sentence directly answers the question, use `none`.

**Conditions:**

- No AI or translation tool.
- No labels suggested by anyone, including the project lead and me.
- Annotator 3 works from the worksheet alone, without the ex8 sheets or any results.
- Return the file as `e2_q2_reconcile_worksheet.annotator3.csv`.

## 3. Debrief record (to be completed by the project lead before merging)

Create `docs/ex9_rq2_backlog/e2_reconciliation_debrief.md` with these fields. Fill them from
what actually happened, not from what should have happened.

| Field | Record |
|---|---|
| Date and format of the debrief | e.g. 2026-09-29, video call, ~20 min |
| Who was present | |
| What annotator 3 was shown | e.g. the κ figures? the item ids 0, 25, 805? annotators 1 and 2's answers on them? |
| What annotator 3 was told | the rule, verbatim as stated to them |
| Annotator 3's stated reason for the original resolution | in their words, e.g. "second-guessed the experimenter's intent; assumed the edited sentence took priority" |
| Whether annotator 3 knew which items disagreed with annotators 1 and 2 | yes / no |
| Worksheet issued | date, and the SHA-256 above |
| Worksheet returned | date, SHA-256 of the returned file |
| AI-free attestation for the relabelling | yes / no, and how it was given |

The third and sixth fields matter most. They decide how much the reconciled overlap κ can mean.

## 4. Merge and analysis

```bash
.venv/bin/python code/ex9_rq2_backlog/e2_reconcile.py --merge results/ex9_rq2_backlog/e2/e2_q2_reconcile_worksheet.annotator3.csv
```

```bash
.venv/bin/python code/ex9_rq2_backlog/e2_reconcile.py --analyse
```

**`--merge`:**

- Refuses a worksheet with added, removed or reordered rows, an edited frozen column, or an
  invalid label.
- Writes `e2_q2_sheet.annotator3.reconciled.csv`, which is the canonical sheet with
  `stated_answer` replaced **only** on the 38 worksheet rows. Notes are untouched.
- Prints all three hashes. The canonical sheet is never modified. Merging a worksheet whose
  answers equal the originals reproduces the canonical file byte for byte, which was checked
  in the scratchpad.

**`--analyse`:**

- Runs `e2_analysis.analyse` unchanged on the reconciled sheet.
- Writes `results/ex9_rq2_backlog/e2_analysis.reconciled_posthoc.json` with a banner.
- The gate block is renamed `post_hoc_thresholds_not_a_gate`, and its verdict is renamed
  `pattern`.

## 5. How the numbers may be reported

- **Negatives under the clarified rule:** a meaningful count of how many construction failures
  one rater finds once the tie-break is explicit. Quote it as post-hoc, alongside the canonical 4.
- **κ against annotators 1 and 2:** **not independent.** The debrief was prompted by
  disagreement with exactly those raters. Quote it only with that sentence attached, and never
  against the 0.70 gate.
- **What cannot come from it:** a gate verdict, E3 unblocking, or any change to the §8 ledger.
  The legitimate route to E3 is E2b ([`e2b_preregistration.md`](e2b_preregistration.md)).
