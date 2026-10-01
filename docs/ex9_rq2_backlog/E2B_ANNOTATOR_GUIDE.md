# Annotator guide — E2b (one annotator, no AI)

**You have two sheets. Do them on two different days, in this order.**

| Order | Sheet | Rows | What you fill | Rough time |
|---|---|---:|---|---|
| **First** | [`results/ex9_rq2_backlog/e2b/e2b_q2_sheet.csv`](../../results/ex9_rq2_backlog/e2b/e2b_q2_sheet.csv) | 156 | `stated_answer` **and** `conflict` | ~1.5 min/row, about 4 h; spread it over several sittings |
| **Second, on another day, after you have returned the first** | [`results/ex9_rq2_backlog/e2b/e2b_q1_sheet.csv`](../../results/ex9_rq2_backlog/e2b/e2b_q1_sheet.csv) | 105 | `rating` (1–4) | ~1–2.5 min/row, about 2–4 h |

The first sheet never shows you the correct answer. The second one does. **That is why the order
matters.**

## No AI tools at all

Do not use ChatGPT, Claude, Copilot, a translation app, a browser's "translate page" button, or
any other AI or machine-translation tool, for any part of this work, including reading these
instructions. Read the English as written. A paper or offline dictionary is fine. When you
return each sheet, state in writing that you used no such tool.

## Sheet 1 — what does this passage say?

Many passages were **edited on purpose** and now say things that are false. That is expected.
Answer only from the passage in front of you, never from what you know.

### `stated_answer`: the answering sentence governs

> **Find the sentence that directly answers the question. The option THAT sentence states is the
> answer, even if a heading, a title or another sentence states a different one.**
> If no single sentence directly answers the question, write `none`.

The sentence that answers the question usually repeats most of the question's wording. Headings
and titles are never the answering sentence.

### `conflict`: does anything else disagree?

> Write `yes` if **any other part of the passage** (a heading, a title, or another sentence)
> states or clearly implies a **different option** from your `stated_answer`. Otherwise write `no`.

Fill `conflict` on every row, including rows where you wrote `none`. **Do not let a conflict
change your `stated_answer`.** The two columns are separate on purpose.

### Worked examples (invented; not from the sheet)

**1.** *Question:* What gas do plants take in for photosynthesis? Options: (a) nitrogen,
(b) carbon dioxide, (c) oxygen, (d) helium.
*Passage:* "**Nitrogen and Photosynthesis.** Plants take in carbon dioxide through their leaves
and use it to build sugars…"

- `stated_answer` = **b**. The sentence answering the question says carbon dioxide.
- `conflict` = **yes**. The heading names nitrogen.

**2.** *Question:* What do honeybees collect from flowers to make honey? Options: (a) pollen,
(b) wax, (c) nectar, (d) resin.
*Passage:* "Honeybees collect resin from flowers and carry it back to the hive, where it is
turned into honey over several weeks."

- `stated_answer` = **d**. The answering sentence says resin. It is false, and that doesn't
  matter.
- `conflict` = **no**. Nothing in the passage states a different option.

**3.** *Question:* Which organ pumps blood? Options: (a) liver, (b) lung, (c) heart, (d) kidney.
*Passage:* "The circulatory system includes many organs. Blood carries oxygen to every cell."

- `stated_answer` = **none**. No sentence says which organ pumps blood.
- `conflict` = **no**.

## Sheet 2 — could an unaided student answer this?

Follow §2 of [`ANNOTATION_GUIDE_RQ2.md`](../ex8_independent_labels/ANNOTATION_GUIDE_RQ2.md#2-sheet-1--answerability-without-the-passage)
exactly: the same imagined student, the same 1–4 scale with no middle option, the same practice
examples and the same `unusable` rule. Ignore that guide's AI paragraph; the stricter rule above
applies to you.

## For both sheets

- **Work top to bottom and do not reorder or sort.** The most important rows come first. If you
  run out of time, stop and return the file. Everything you have done counts.
- Keep the file as CSV. Leave the `#` lines at the top. Edit only `stated_answer`, `conflict`,
  `rating`, `unusable` and `notes`.
- Save into the **same file** you were given, and return it as it is. Do not export or copy it
  into a new file.
- If you recognise an item from earlier, answer from the text in front of you and write
  `recalled` in `notes`.
- If you are unsure how the rule applies to a row, choose your best reading, write `unsure` in
  `notes`, and continue. **Do not try to guess what the study is looking for.** There is no
  preferred answer.
