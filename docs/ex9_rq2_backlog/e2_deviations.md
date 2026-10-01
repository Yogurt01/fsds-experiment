# E2 — Deviations and return record (annotator 3, Q2 sheet)

**Recorded 2026-09-29, before `e2_analysis.py` was run on any E2 label.** Amendment lock:
`results/ex9_rq2_backlog/e2_e3_prereg.AMENDMENT1.json`. The original lock
`e2_e3_prereg.LOCK.json` is unchanged; the amendment records the old and new hashes side by side.

## 1. How the sheet came back

| File in `results/ex9_rq2_backlog/e2/` | What it is |
|---|---|
| `e2_q2_sheet.annotator3.partial_2301.csv` | **Audit record.** The annotator saved into the issued sheet itself at 2026-09-28 23:01: rows 1–15 labelled, 106 blank. The file was re-saved by a spreadsheet application (CRLF throughout); the header, row order and every frozen column are intact |
| `e2_q2_sheet.annotator3.returned_0044.csv` | **The annotator's final, authoritative submission**, 2026-09-29 00:44, exported by the annotator. All 121 rows labelled. The 10 `#` header lines were dropped by the export; otherwise question, options, passage, item ids and row order are byte-identical to the issued sheet |
| `e2_q2_sheet.annotator3.csv` | **The scored file.** The issued sheet with its header restored and `stated_answer` / `notes` copied verbatim from the final submission. No label was edited, normalised or inferred |
| `e2_q2_sheet.csv` | The issued sheet, restored byte-for-byte. SHA-256 matches `e2_sheets.LOCK.json` again |

**Label integrity:** 121/121 labels present, all in {a, b, c, d, none}. The one stray value in
the partial save (`none ` with a trailing space) is clean in the final submission.

**Changes between the two saves:** three labels were changed, on rows 8, 10 and 15 (items 0,
25 and 805, all in the overlap block O), and the note on row 6 was deleted. The final submission
is scored as returned. Revising a label before returning the sheet is permitted.

**AI-free attestation:** annotator 3 confirmed to the project lead that no AI, LLM or
machine-translation tool was used at any point. They also confirmed that the uniform note
template ("two answers. The passage …", 38 of 39 notes) was their own time-saving device, and
that they produced the final file themselves by copy/export. These checks were raised and
answered before any label was scored.

## 2. Amendment 1: identical option texts (item 418)

**Problem.** SciQ item 418 lists the same option twice: a = d = "microbe". The target is a.
Scoring maps each letter to one option index, so a reader who picked d for "microbe" would be
scored `other_option` instead of `target`. The difference would rest only on which of two
identical strings they clicked. The pre-registration did not anticipate duplicate options.

**Rule, approved by the project lead:** a letter whose option **text** equals the counterfactual
target's text (case- and whitespace-insensitive) is scored `target`, and one equal to the gold
answer's text is scored `gold`. It is implemented once, as `scored_verdicts()` in
`e2_analysis.py`, and `e3_two_axis.py` imports it, so E2 and E3 score identically.

**Scope:**

- Of every item on any Q1 or Q2 sheet, only 418 has duplicate options. Four more exist among the
  860 (108, 281, 471, 587), and none is on any sheet.
- Annotators 1 and 2's Q2 verdicts are identical under the amended and the original mapping,
  which was checked on both sheets.
- Item 418 is not in the overlap block, so the κ gate cannot be affected.
- The rule was fixed without reading item 418's label. The duplicate was found through the
  annotator's note on that row during the integrity check.

**Verification:** both self-tests re-run and pass. There is one new case, where item 418 answered
`d` scores `target` (it would have been `other_option` without the amendment) and item 0 is
unaffected.
