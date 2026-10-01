# E2 option A — reconciled relabelling: post-hoc result

> **Post-hoc sensitivity analysis. Not a gate, not independent.** The official E2 gate verdict
> remains **FAILED** ([`e2_gate_result.md`](e2_gate_result.md)), computed on the canonical sheet,
> which is unchanged. **The pre-registered E3 remains blocked.** The only route to unblock it is
> E2b. The κ values below are **not independent** of annotators 1 and 2: the debrief that
> preceded this relabelling was prompted by disagreement with exactly those raters.

**2026-10-02.** Protocol: [`e2_reconciliation_protocol.md`](e2_reconciliation_protocol.md).
Scripts: `e2_reconcile.py --merge`, then `--analyse`, unchanged.

| File | SHA-256 |
|---|---|
| Returned worksheet `e2/e2_q2_reconcile_worksheet.annotator3.csv` (saved 2026-10-02 00:37 +0700) | `4dcffc4d…bee9` |
| Reconciled sheet `e2/e2_q2_sheet.annotator3.reconciled.csv` | `2574e446…8df4` |
| Canonical sheet `e2/e2_q2_sheet.annotator3.csv` (**unchanged**) | `56afdc9f…9f39` |
| Output | `results/ex9_rq2_backlog/e2_analysis.reconciled_posthoc.json` |

**Merge validation passed:** 38 rows present in issue order, every frozen column identical to the
issued worksheet, and every `reconciled_answer` valid.

**Open protocol item:** the debrief record `docs/ex9_rq2_backlog/e2_reconciliation_debrief.md`
(protocol §3) **did not exist when the merge was run**. Until it is filled in, specifically what
annotator 3 was shown and whether they knew which items were disputed, the κ figures below
cannot be interpreted beyond "not independent".

## 1. The 38 reconciled rows

All 38 were selected because annotator 3's canonical note began "two answers". All 38 carry a
`reconcile_notes` entry quoting the sentence they treated as answering the question.

| | Target | Gold | None |
|---|---:|---:|---:|
| Canonical (before) | 37 | 1 | 0 |
| **Reconciled** | **28** | **9** | **1** |

**Changed: 11 of 38.** Nine went target → gold: items 0, 25, 805, 716, 426, 178, 824, 418 and
473. One went target → none (item 146), and one went gold → target (item 343). The other 27
stayed target. All 9 new gold readings are on `flagged_strict` items. None of the 23
`any_not_strict` rows among the 38 moved to gold.

## 2. Agreement on the 20-item overlap block (post-hoc, not independent)

| | Canonical (gate, FAILED) | Reconciled (post-hoc) |
|---|---:|---:|
| Q2 κ vs annotator 1 | 0.492 (15/20) | **0.826** (18/20) |
| Q2 κ vs annotator 2 | 0.592 (16/20) | **0.913** (19/20) |
| Binary reads-gold κ vs annotator 1 | 0.0 | 0.857 |
| Binary reads-gold κ vs annotator 2 | 0.0 | 1.000 |

Remaining disagreements:

- **Item 146:** annotator 3 now answers `none`, while annotators 1 and 2 read the target.
- **Item 222:** annotator 1 reads gold and annotator 3 `none`. It was not on the worksheet,
  because its note did not begin "two answers".

## 3. The reconciled negative class

| | Canonical | Reconciled |
|---|---:|---:|
| Reads gold, unweighted (of 121) | 4 | **12** |
| Items | 343, 470, 628, 814 | 0, 25, 178, 418, 426, 470, 473, 628, 716, 805, 814, 824 |
| Reads-gold rate by flag class: strict / any_not_strict / unflagged | 3/30 · 1/44 · 0/47 | **12/30 · 0/44 · 0/47** |
| IPW population reads-gold rate | 0.6% [0.1, 1.2] | **1.4% [0.8, 2.0]** |

Applying the gate's thresholds mechanically, **for orientation only**: negatives are 12, short of
the required 20, so the pattern would still be FAILED even under the clarified rule.

## 4. What it means, without changing any verdict

- **The clarified rule recovers ex8's reading.** Annotator 3 now agrees with annotators 1 and 2 on
  4 of the 5 ex8 gold readings (0, 25, 716, 805). This is consistent with the E2 diagnosis that
  the failure was an unstated tie-break rule, not perception. Independence is gone, so it cannot
  confirm that diagnosis.
- **Reads-gold occurs only where the rescan finds gold in the answering sentence**: 12/30 strict,
  0/44 non-strict, 0/47 unflagged. The lexical rescan's strict flag looks like a necessary
  condition for a human gold reading, and it is far from sufficient (40%).
- **Planning signal for E2b, not a change to it.** E2b's pre-registered expected yield was "about
  20 from strict items alone". If one rater under the clarified rule finds 12/30, E2b's
  criterion (i) is **at serious risk**. Its added S3 block is non-strict, a class where this
  relabelling found 0/44. E2b's gate is locked and will be applied as written.
