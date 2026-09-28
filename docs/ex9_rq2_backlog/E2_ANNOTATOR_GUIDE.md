# Annotator guide — E2 (one annotator, no AI)

**You have two sheets, and you do them on two different days, in this order.**

| Order | Sheet | Rows | What you fill | Rough time |
|---|---|---:|---|---|
| **First** | [`results/ex9_rq2_backlog/e2/e2_q2_sheet.csv`](../../results/ex9_rq2_backlog/e2/e2_q2_sheet.csv) | 121 | `stated_answer` | ~1.5 min/row, about 3 h; two sittings are fine |
| **Second, another day, after you have returned the first** | [`results/ex9_rq2_backlog/e2/e2_q1_sheet.csv`](../../results/ex9_rq2_backlog/e2/e2_q1_sheet.csv) | 70 | `rating` (1–4) | ~1–2.5 min/row, about 1–3 h |

The first sheet never shows you the correct answer. The second one does. **That is why the order
matters.** If you saw the correct answer first, you could not read the edited passages in the
first sheet fresh.

## The one rule that is new: no AI tools at all

Do not use ChatGPT, Claude, Copilot, a translation app, a browser's "translate page" button, or
any other AI or machine-translation tool, for any part of this work, including reading the
instructions. Read the English as written. Use a paper or offline dictionary if you need a word.

*Why:* the passages in the first sheet were **edited on purpose**, and some now contain awkward
or wrong wording. A translation tool tends to "fix" exactly that, which would change what you
are being asked to read. The previous annotators used translation. You are the check that has
none.

## Sheet 1 — what does this passage say? (`stated_answer`)

Read the passage. **Which of the four options does THIS passage state or clearly imply is the
answer?** Write `a`, `b`, `c` or `d`, or `none` if it points to none of them.

- Answer only from the passage in front of you. Do not use what you know about science.
- Many passages were edited and now say something false. That is expected. If the passage says
  *"hydrogen fuel cells provide gravity for spacecraft"*, the answer is `gravity`.
- Some passages point to **two** options, the edited one in one place and a different one in
  another. Pick the option **the passage as a whole most clearly gives as the answer**, and write
  `two answers` in `notes`. Those rows are some of the most useful ones in the sheet.
- Awkward grammar ("a substance boiling is called…") is part of the editing. Read past it.

## Sheet 2 — could an unaided student answer this? (`rating`)

Follow §2 of the RQ2 guide [`ANNOTATION_GUIDE_RQ2.md`](../ex8_independent_labels/ANNOTATION_GUIDE_RQ2.md#2-sheet-1--answerability-without-the-passage)
exactly: the same imagined student, the same 1–4 scale with no middle option, the same practice
examples and the same `unusable` rule. Ignore that guide's AI paragraph; the stricter rule above
applies to you.

## For both sheets

- **Work top to bottom and do not reorder or sort.** The most important rows come first. If you
  run out of time, stop wherever you are and return the file. Nothing needs to be finished for
  what you have done to count.
- Keep the file as CSV. Leave the `#` lines at the top. Edit only `stated_answer` / `rating`,
  `unusable` and `notes`.
- If you recognise an item from earlier, answer from the text in front of you and write
  `recalled` in `notes`.
- Save as `e2_q2_sheet.annotator3.csv` and `e2_q1_sheet.annotator3.csv`, and return each one when
  it is done.
- In a note to whoever runs the study, state that you used no AI or translation tool. If you did
  use one at any point, say so. That is better than leaving it out.
