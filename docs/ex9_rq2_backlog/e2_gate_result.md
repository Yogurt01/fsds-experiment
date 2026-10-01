# E2 — Gate result: FAILED

**2026-09-29.** Pre-registration: [`e2_preregistration.md`](e2_preregistration.md), with amendment 1
recorded in [`e2_deviations.md`](e2_deviations.md). Output: `results/ex9_rq2_backlog/e2_analysis.json`.
Scored file: `results/ex9_rq2_backlog/e2/e2_q2_sheet.annotator3.csv` (121/121 labelled).

## 1. Verdict

| Criterion | Required | Result | Pass |
|---|---|---|---|
| (i) reads-gold negatives, unweighted | ≥ 20 | **4** (343, 470, 628, 814) | ❌ |
| (ii) Q2 κ on overlap block O vs annotator 1 | ≥ 0.70 | **0.492** (raw agreement 15/20) | ❌ |
| (ii) Q2 κ on overlap block O vs annotator 2 | ≥ 0.70 | **0.592** (raw agreement 16/20) | ❌ |

**E2 gate FAILED on both criteria. As pre-registered, E3 is not run, and the report records that the
instrument could not be built as specified.** The project lead makes the formal decision.

The overall reading counts are target 116, gold 4, other option 0, none 1. By flag class the
reads-gold rate is 3/30 on strict items, 1/44 on `any_not_strict` and 0/47 on unflagged items.
The IPW population reads-gold rate is 0.6% [0.1, 1.2].

## 2. Where the disagreement sits (exploratory, no decision weight)

**Every disagreement in the overlap block is on an item annotator 1 read as gold.** Annotator 3
agreed with annotator 1 on all 15 other rows, and on all five of these items wrote a conflict
note:

| Item | Annotator 1 | Annotator 3 | Annotator 3's note, summarised |
|---|---|---|---|
| 0 | gold | target | two answers: body says *oxidants*, heading edited to *Oxygen* |
| 25 | gold | target | two answers: body says *immune systems*, heading edited |
| 222 | gold | none | the passage's answer is not among the options |
| 716 | gold | target | two answers: *antioxidants* defined, edited sentence elsewhere |
| 805 | gold | target | two answers: *acids* stated, then *base fog / base rain* |

So annotator 3 **saw** the surviving gold statement on every one of these items. The raters
disagree on **how to resolve a passage that states two answers**, not on what the passage says.

**The resolution rule changed during the task.** In the 23:01 partial save, items 0, 25 and 805
were read as gold, which agrees with ex8. In the final submission all three were changed to the
target. From then on annotator 3 resolved conflicts toward the edited sentence: of 38 rows noted
"two answers", 37 are scored target.

**The likely cause is the E2 guide, not the rater.** It said to "pick the option the passage as a
whole most clearly gives as the answer" when two are stated. That leaves the direction of the
tie-break open, and ex8's guide had no such instruction. The wording was mine. A rater who
reasonably treats the edited sentence as the passage's "answer" will score every construction
failure as a target reading, which is exactly the class E2 was built to count.

**The conflict notes independently confirm the rescan.** All 38 "two answers" rows are
rescan-flagged items (15 `strict`, 23 `any_not_strict`), and **none of the 47 unflagged rows
drew one**. A new, AI-free reader detected passage conflicts only where the lexical check found
residual gold. That supports the rescan's specificity and gives no sign of leaks the matchers
miss (H4). This is exploratory and was not part of the pre-registered reads-gold count.

**Post-hoc reanalysis cannot rescue the gate.** Counting any conflict note as a negative gives 42
negatives, but a binary κ of only 0.50 against annotator 1, because annotator 3 also flags
conflicts that annotators 1 and 2 resolved as target. It is also a rule chosen after seeing the
labels, so it is reported here only to show the failure is not a matter of threshold.

## 3. Consequences

- **O1 remains open.** Q2 still has the 5 ex8 negatives, and no enlarged negative class exists.
- **E3 is not run.** H2 and O4 stay open.
- **The Q1 sheet (70 rows) has not been issued.** Its only purpose was E3's joint label. Whether
  to spend the annotator's hours on it now is the lead's decision.

## 4. Options for the lead (none started)

1. **Close E2 as failed** and report O1 as unresolved in the synthesis.
2. **Run a new pre-registered E2b** whose guide states the conflict rule explicitly. For example,
   use a three-way label: `target` / `gold` / `conflict` (the passage states both). `conflict`
   is a pre-declared negative, and the gate is recomputed on a fresh overlap block. Annotator 3
   has now read these passages, so E2b would need a new rater, or would have to accept and
   disclose annotator 3's prior exposure.
3. **Use the rescan flag plus a human conflict judgement as the instrument** rather than a
   forced single answer. The 38/0 split above suggests the conflict judgement is the reliable
   quantity. It would have to be pre-registered as such before any new labels.
