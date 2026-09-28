# E4 — Saturation decomposition of `D`'s `(1−P)` gate

**Status: done. Committed data only; no inference.** Tests H3 of
[`rq2_research_synthesis.md`](../synthesis/rq2_research_synthesis.md) §6: *the gate's failure at LLM
scale is structural, not a tuning problem.*

| | |
|---|---|
| Script | `code/ex9_rq2_backlog/e4_saturation_decomposition.py` |
| Output | `results/ex9_rq2_backlog/e4_saturation_decomposition.json` |
| Inputs | `results/ex6_psfd_score/psfd_scores_sciq_test_full.json` (4 encoders), `psfd_scores_qwen3_4b_sciq.json` (Qwen3-4B); 860 CF-eligible SciQ items each |
| Decision rule | Fixed in the script header before the first run (ε = 0.01, share ≥ 0.90, ρ ≥ 0.80) |

**Verdict: H3 SUPPORTED under the pre-registered rule.** The evidence that carries the conclusion
is the mass identity and the tie block below, both exact, not the five-point correlation, which
is fragile (§4).

---

## 1. Reproduction of the committed figures

Every figure the synthesis quotes from ex6 is reproduced exactly before anything new is read:
Qwen3-4B has 88.1% of `D` exactly zero, 94.2% of items with `(1−P) < 0.01` (also asserted against
ex6's `pair_census`), 99.5% of zeros gate-attributable, and Tier-1 AUC 0.600 for `D` against 0.997
for `D′`. On albert, scibert and mpnet, `frac(D = 0)` equals `frac(D′ = 0)` exactly; on t5 they
differ by one item.

## 2. Per-solver decomposition

`D = (1−P)·D′`, so every zero of `D` has exactly one of four causes. **f-side**: `D′ = 0`, meaning
`max(F,0)` or `S` is zero and the gate is innocent. **gate-only**: `D′ > 0` and `1−P = 0`.
**both**: both factors are zero. **underflow**: neither factor is zero but the product is; this
never occurs. *Effective* zeros count an item as gate-suppressed when `D′ > 0` and `(1−P) < ε`, so
the gate removes more than 99% of its signal.

| Solver | Setting-A acc | `(1−P)<0.01` | `D = 0` | `D′ = 0` | gate share, exact zeros | gate share, effective (ε=0.01) | gate-removed mass | `P == 1.0` exactly |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| albert-xlarge-v2 | 26.4% | 0.0% | 16.9% | 16.9% | 0.0% (0/145) | 0.0% | 24.4% | 0 |
| scibert-uncased | 36.2% | 0.0% | 11.2% | 11.2% | 0.0% (0/96) | 0.0% | 30.1% | 0 |
| t5-small-ssm-nq | 40.0% | 11.2% | 6.7% | 6.6% | 1.7% (1/58) | 61.5% (91/148) | 41.6% | 1 |
| mpnet-base | 51.5% | 0.1% | 6.2% | 6.2% | 0.0% (0/53) | 1.9% (1/54) | 43.0% | 0 |
| **Qwen3-4B** | **95.2%** | **94.2%** | **88.1%** | **0.5%** | **99.5% (754/758)** | **99.5% (808/812)** | **90.9%** | **756 (87.9%)** |

On the encoders, `D`'s zeros are `F`'s zeros. On Qwen they are the gate's. The gate-removed share of
`D′`'s mass rises monotonically with Setting-A accuracy across all five solvers (ρ = 1.0; this
statistic is not in the pre-registered rule and is reported as a supplement).

## 3. Why the failure is structural

**The attenuation is a fixed function of `P`.** `Σ D / Σ D′` equals the `D′`-weighted mean of
`(1−P)`. This is an algebraic identity, verified to 0 absolute difference on every solver, with
per-item residuals ≤ 1.1e-16. The gate adds no information beyond a reweighting by zero-context
confidence. When a solver is confident without the passage, the gate removes that item's signal,
whatever the passage did.

**The tie block sets a ceiling that no reparameterisation can lift.** On Qwen3-4B, 756 of 860
items have `P` saturated to exactly `1.0` in floating point, including **756 of 819 (92.3%) of
`both_correct`**, the bucket RQ2 exists to look inside. P takes only 91 distinct values across 860
items. Any gate `g(P)` is constant on a tied block, so:

- if `g(1) = 0`, the block is erased (this is `D`);
- if `g(1) > 0`, the block is ranked exactly as `D′` ranks it, and the gate does nothing there.

The `(1−P)^γ` family demonstrates this: Tier-1 AUC on Qwen is **0.600 for every γ ∈ {1, 0.5, 0.25,
0.1}**. Threshold, power or floor changes cannot move it. Only removing the multiplicative gate can.

**On Qwen, `D`'s ranking is just the gate's ranking.** `D`'s Tier-1 AUC (0.600) is within 0.004 of
`(1−P)` alone (0.596). The same holds within `both_correct` (0.565 vs 0.563, against `D′` at 1.000).

**On the encoders the gate costs little discrimination.**

| Tier-1 AUC (circular; §5) | albert | scibert | t5 | mpnet | Qwen3-4B |
|---|---:|---:|---:|---:|---:|
| `D`, all eligible | 0.769 | 0.783 | 0.771 | 0.946 | **0.600** |
| `D′`, all eligible | 0.767 | 0.765 | 0.728 | 0.963 | **0.997** |
| `D`, within `both_correct` | 0.737 | 0.815 | 0.892 | 0.931 | **0.565** |
| `D′`, within `both_correct` | 0.729 | 0.806 | 0.989 | 0.969 | **1.000** |

On all eligible items the gate slightly helps albert, scibert and t5 and costs mpnet 0.017. Within
`both_correct` it already costs t5, the encoder with the most confident zero-context answers
(11.2% at `(1−P) < 0.01`), 0.097. At Qwen scale it costs 0.435.

## 4. Decision, and how fragile the tracking check is

| Condition | Result | Pass |
|---|---|---|
| (i) mass identity holds on every solver | 0 difference on all five | ✅ |
| (ii) highest Setting-A solver's gate share of effective zeros ≥ 0.90 | Qwen3-4B 0.995 | ✅ |
| (iii) Spearman(Setting-A accuracy, gate share) ≥ 0.80 | **0.872** | ✅ |

**H3 SUPPORTED.**

Condition (iii) depends on ε, and the report states it plainly:

| Gate-share definition | ρ vs Setting-A accuracy |
|---|---:|
| effective, ε = 0.01 (pre-registered) | 0.872 |
| effective, ε = 0.05 | 0.872 |
| effective, ε = 0.001 | **0.671** |
| exact zeros | **0.671** |
| gate-removed mass (supplementary) | 1.000 |

The drop comes from three encoders tied at a share of 0: with five points, a single rank swap moves
ρ a long way. This is the synthesis's stated limit. Four solvers cluster at Setting-A accuracy
0.26–0.52 and one sits at 0.95, so the result is a **two-cluster mechanism, not a dose-response
curve**. The conclusion does not rest on (iii). It rests on (i) and the tie block, which are exact
and do not depend on how many solvers there are.

## 5. Caveats

- **The AUCs are circular.** Both `D′` and the Setting-C class contain `MarginC` (ex6 §14). Here
  they measure only how much ranking the gate *removes* relative to `D′`. They say nothing about
  whether `D′` is a good metric. `D′`'s 1.000 on Qwen within `both_correct` is the circularity
  itself.
- **Qwen3-4B is the only saturated solver.** No Setting-C run exists for Qwen2.5-7B (its
  committed runs are ex1, ex3 and ex4 only). A second LLM point would need a new
  `run_counterfactual_qwen.py` run, which does not fit on the local 4 GB GPU.
- **This closes the gate question, not the prior question.** Rejecting `(1−P)` as a
  *multiplicative gate* does not mean prior answerability is irrelevant. H2/E3 asks whether it
  belongs on a separate axis, `(P̂, F̂)`, instead of inside a product.

## 6. What changes

- **O5 is resolved.** `(1−P)` as a multiplicative gate is rejected for LLM-scale solvers on
  structural grounds. The `D` vs `D′` question is closed without further formula search, as the
  synthesis's criterion specified.
- **H3 moves** from HYPOTHESIS to ESTABLISHED (mechanism). The five-point tracking correlation is
  recorded as supportive but ε-sensitive.
- **E3's two-axis rule is unaffected.** It uses `P̂` as its own axis, not as a gate. The tie block is
  a warning for E3 too: on a saturated solver, `P̂` cannot rank within the tied block, so E3's rule
  must break ties on `F̂` alone. The E3 pre-registration should state this.
