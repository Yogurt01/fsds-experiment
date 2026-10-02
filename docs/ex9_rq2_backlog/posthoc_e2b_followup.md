# Post-hoc follow-up diagnostics on E2b's labels (D4, D5, Q4B, X2)

> **Post-hoc, exploratory, not pre-registered, not gated.** Declared in the header of
> `code/ex9_rq2_backlog/posthoc_e2b_followup.py` on 2026-10-02, after the E2b gate FAILED and after
> [`posthoc_e2b_diagnostics.md`](posthoc_e2b_diagnostics.md) was committed. **Nothing here alters
> any verdict:** E2 FAILED, E2b FAILED, E3 blocked, H2 / O4 / O1 open. Committed data only.
> Outputs: `results/ex9_rq2_backlog/posthoc_e2b_{D4,D5,Q4B,X2}.json`, each carrying the same banner.

## D4 — Consensus negative set

**Raters counted:** annotators 1 and 2 (ex8), annotator 3 *canonical* (E2, independent, under the
unclarified guide) and annotator 4 (E2b). Annotator 3's *reconciled* reading is shown but never
counted, because it is post-hoc and not independent. **Consensus = at least 2 of the 4
independent raters read gold.**

**Coverage:** 188 items rated. Only 23 items have 3 or 4 raters; S3-only items have 1 rater and
cannot reach consensus.

| Item | Flag | Gold votes / raters | a1 · a2 · a3 · a4 | a3 reconciled (not counted) | Gold → target | Sentence still stating gold |
|---:|---|:-:|---|---|---|---|
| **0** | strict | **3/4** | G · G · T · G | G | oxidants → Oxygen | "…such as O 2 or F2, are called**oxidants**…" |
| **25** | strict | **3/4** | G · G · T · G | G | immune system → respiratory system | "…chronic disease associated with deficiencies of the **immune systems**" |
| **716** | strict | **3/4** | G · G · T · G | G | antioxidants → neurotransmitters | "An **antioxidant** is a molecule that inhibits the oxidation…" |
| **805** | strict | **3/4** | G · G · T · G | G | acid → base | "Certain air pollutants form **acids** when dissolved in water droplets…" |
| **222** | strict | 2/4 | G · none · none · G | none | chemical state of solute → similar state of solute | "…dependent upon the chemical identity of the solute" |
| **343** | non-strict | 2/2 | – · – · G · G | **T** | complete and incomplete → complete and simple | "They are called incomplete and complete and simple digestive systems" |
| **470** | strict | 2/2 | – · – · G · G | G | vaccine → infection | "Production of **Vaccines**…" (heading) + "…**vaccination** strategies" |
| **628** | strict | 2/2 | – · – · G · G | G | arthropod → sauropod | "Traits of **arthropods** include three body segments…" |
| **814** | strict | 2/2 | – · – · G · G | G | orbit the earth → overlap the earth | "…causes the Moon to **orbit Earth**" |

**9 high-confidence construction failures.**

- The core is items 0, 25, 716 and 805 (3/4 votes). The only dissent is annotator 3's original
  reading under the guide that left the tie-break unstated.
- Annotator 4's five other gold readings (178, 418, 426, 473, 824) rest on annotator 4 alone. Annotator 3 read
  them as target under the old rule and as gold only after reconciliation, which doesn't count.
- On item 343, annotator 3's reconciliation moved *away* from gold. The two independent votes
  still make it consensus.

## D5 — Corpus figures excluding the 14 human-confirmed leaks

ex7's `_metrics_for` and `_kda_estimators` are used unchanged. The 30-item lexical exclusion
**reproduces the committed ex7 deltas exactly** (asserted). The two sets overlap on 13 items;
item 343 is human-only.

| Largest shift across solvers (pp) | Lexical exclusion (30) | **Human-confirmed exclusion (14)** |
|---|---:|---:|
| Prior-dependent rate, all eligible | 1.27 | **1.16** |
| Prior-dependent %, within `both_correct` | 1.46 | **1.08** |
| Context-verified accuracy | 0.72 | **0.60** |
| Raw accuracy with fact | 0.48 | **0.49** |
| Hard retention (published 70.4%) | 71.4% | **71.2%** |
| Soft retention (published 55.4%) | 56.1% | **56.0%** |

**ex7's conclusion holds and tightens.** Corrected corpus figures move by **≤ 1.16 pp** under
human-confirmed exclusions, against ≤ 1.46 pp under lexical ones. The ensemble prior-dependent
rate goes from 13.37% to 12.53%, and every solver keeps its rank.

## Q4B — Qwen3-4B: prior dominance or distraction?

The 139 passages annotator 4 reads as the target, split by annotator 4's `conflict` flag:

| Override rate (Wilson 95%; IPW) | Clean (`conflict = no`, n = 60) | Conflicted (`conflict = yes`, n = 79) |
|---|---|---|
| **Qwen3-4B** | **60.0%** [47.4, 71.4]; IPW 62.4% | **59.5%** [48.5, 69.6]; IPW 51.1% |
| Encoder ensemble | 13.3% [6.9, 24.2]; IPW 5.6% | 19.0% [11.9, 29.0]; IPW 16.3% |
| t5-small-ssm-nq | 33.3%; IPW 28.7% | 44.3%; IPW 38.0% |
| scibert-uncased | 13.3%; IPW 20.7% | 27.8%; IPW 23.9% |
| mpnet-base | 3.3%; IPW 0.3% | 6.3%; IPW 5.4% |

Qwen3-4B's zero-context P is exactly 1.0 on **34 of its 36** clean-passage overrides and on 45 of
its 47 conflicted ones. On unflagged, clean passages alone it overrides 28 of 44 (64%).

**Qwen3-4B's override is prior dominance, not distraction.** It ignores a passage a human reads as
cleanly stating the target as often as one with residual gold, and almost every override sits on
an item it already "knows" with P = 1.0. This connects E4's saturation mechanism to behaviour: the
items whose prior is saturated are the ones where the context loses.

**The encoders differ: they are partly distracted.** The ensemble's override rate rises from 13%
to 19% (IPW 6% to 16%) when residual gold co-occurs. That matches D1's G2 and D2's flag gradient.

## X2 — Metrics with `conflict` as the negative class (discussion material)

Orientation: positive = `conflict = no` (clean passage). Cell-stratified bootstrap, 2000 draws.

| Metric | All 156 rows (64 / 92), unweighted · IPW | Reads-target rows only (60 / 79), unweighted · IPW |
|---|---|---|
| F | 0.548 · 0.628 [0.477, 0.758] | 0.526 · 0.518 [0.388, 0.656] |
| D′ | 0.541 · 0.623 | 0.520 · 0.516 |
| D | 0.454 · 0.576 | 0.409 · 0.469 |
| KDA_cont | 0.415 · 0.543 | 0.420 · 0.481 |

**No metric detects interference.** Every interval spans chance. Once failed substitutions are
removed (reads-target rows), F, D, D′ and KDA_cont all sit at about 0.5. F's strong Q2 separation in
X1 (0.93) therefore comes **entirely from failed substitutions**. Residual gold that a human
resolves correctly but notices is invisible to every candidate metric.

## Summary for future design (no verdict changes)

| | Finding |
|---|---|
| D4 | **9 consensus construction failures.** 4 of them (0, 25, 716, 805) are agreed by 3 of 4 independent raters |
| D5 | Excluding the human-confirmed leaks moves corpus figures by **≤ 1.16 pp**. ex7's "≤ 1.5 pp" holds |
| Q4B | Qwen3-4B's ~60% override is **prior dominance**: the same on clean and conflicted passages, and 34/36 of clean overrides have P = 1.0. The encoders are additionally **distracted** by residual gold (13% → 19%) |
| X2 | No metric detects `conflict` (AUC ≈ 0.5 on reads-target rows). Interference is a label-noise source that the P/S/F/D family cannot see |

**Implications for a future benchmark or instrument, as discussion only:**

1. A substitution check should be judged against the human `conflict` signal, which
   `flagged_any` approximates (D3: P 0.82, R 0.97), not only against gold reading.
2. Any context-reliance metric for LLMs has to handle a solver whose prior is saturated and which
   ignores clean context about 60% of the time. That is the E4 regime, now seen in behaviour.
3. Encoder-scale "override" labels mix prior and distraction. Clean-context subsets give purer
   estimates.
