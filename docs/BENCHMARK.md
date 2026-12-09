[Model card](https://huggingface.co/TheRofli/mneme-d1) · [Technical report](TECHNICAL_REPORT.md) · [Benchmark](BENCHMARK.md) · [Limitations](LIMITATIONS.md) · [Code](https://github.com/TheRofli/mneme-d1)

# Benchmark

All numbers below come from the frozen final run on the held-out test split (stage E6, 8 December 2026). The protocol and the scoring code were frozen before the test split was opened and were not changed afterwards.

## Decisions

`mneme-d1` computes every decision with unchanged `elephant-1` weights; the writing adapter is switched off whenever a decision is computed. Decision quality is therefore `elephant-1`'s own, including its published Decision Index results. We verified the identity directly:

| Check | Result |
| :--- | :--- |
| Probabilities before loading the adapter, with the adapter idle, and after generating text | identical, max difference 0.0 over 1,207 probabilities (103 cases) |
| Decision flips | 0 |
| Clean install from the published files, two runs on different GPUs (12 cases, 6 languages) | identical before and after writing, max difference 0.0; explanation texts identical between the runs |

The identity holds for full-precision weights on the same hardware and software stack. Quantised builds are separate artefacts and are not covered by it.

Public decision benchmarks, as published by Base Labs for `elephant-1` (not re-run by us):

| Benchmark | mneme-d1 = elephant-1 (9B) | For reference |
| :--- | :-: | :--- |
| Jev Decision Index 0.4 | 62.65 | Jev 1.14: 62.2 · mammoth-1 (27B): 71.24 |
| Artificial Analysis Decision Index (Base Labs replica) | 65.2 | d1-ultra: 65 · mammoth-1: 65.9 |

## Explanations: `mneme-d1-bench-v0`

**Data.** 1,200 synthetic cases: 360 development, 600 test, 240 calibration. Six languages (en, ru, es, de, fr, zh). The test split uses domains that neither the writer nor the thresholds ever saw. Each case is an input (JSON record or text) with a typed question, into which *planted facts* were written: statements that plausibly bear on the decision. Inputs also contain interface and bookkeeping fields that should not matter.

**Ground truth.** For every planted fact and every evaluated model we replace the fact's value with its opposite and re-ask the model. A fact is *active* for that model when the decision moves by at least 0.40 in log-odds, or 0.08 in probability, or the top option changes. Ground truth is therefore per model: the same fact can be active for one model and inactive for another.

**Case types.** *Clean*: every planted fact is active. *Mixed*: some planted facts are plausible but do not move the model. Mixed cases are the ones where plausible-sounding explanations go wrong.

**Metric.** An explanation is counted as correct (`FaithfulHit`) when it cites at least one active planted fact, cites no inactive planted fact and cites no inert interface field. Comparisons are paired, on decisions the model itself is unsure about ("disputed"), with the exact McNemar test.

**Systems.**

| System | What it does |
| :--- | :--- |
| mneme-d1 | measures, then writes; cites only measured fragments |
| elephant-1 explaining itself | same writer, no measurement, asked to explain the decision |
| Qwen3.5-9B / Gemma-4-12B self-explanation | the model decides and explains its own decision in one answer |
| OpenDecider-9B | open decision model with built-in rationales |
| List every fact | names every planted domain fact without looking at the model |

## Results on disputed test decisions

| | mneme-d1 | elephant-1 self | Qwen3.5-9B | Gemma-4-12B | OpenDecider-9B | List every fact |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| Correct overall | 60.6% | 58.5% | 68.5% | 84.0% | 63.7% | 71.7% |
| Clean cases | 65.7% | 78.1% | 74.0% | 87.6% | 71.0% | 100% |
| Mixed cases | 47.8% | 8.7% | 55.0% | 75.0% | 45.9% | 0% |
| Cites a fact that does not move the model | 28.4% | 89.7% | 77% | 56.1% | 61% | 100% |

Paired comparisons with `mneme-d1` (difference in overall correctness, n, McNemar p):

| Against | Difference | n | p |
| :--- | :-: | :-: | :-: |
| List every fact | −11.1 points | 325 | 0.0016 |
| elephant-1 self | +2.2 | 325 | 0.60 |
| OpenDecider-9B | −1.0 | 292 | 0.86 |
| Qwen3.5-9B | −7.3 | 314 | 0.065 |
| Gemma-4-12B | −23.6 | 318 | < 0.001 |

On mixed cases `mneme-d1` beats the self-explanation of the same model by 39 points (p < 0.001) and the fact list by 48 points. On clean cases it loses to both.

### ERASER comprehensiveness

A standard deletion metric: remove every fragment the explanation cites and measure how far the probability of the chosen option falls, on each system's own deciding model. Higher is better, but the metric rewards citing more fragments.

| | mneme-d1 | elephant-1 self | Qwen3.5-9B | OpenDecider-9B | Gemma-4-12B |
| :--- | :-: | :-: | :-: | :-: | :-: |
| Mean drop in probability | 0.347 | 0.377 | 0.458 | 0.288 | 0.701 |
| Decision flips after removal | 60.0% | 64.7% | 54.6% | 64.0% | 73.9% |

### By language (correct overall)

| | en | ru | es | de | fr | zh |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| mneme-d1 | 75.9% | 74.1% | 52.5% | 52.8% | 50.9% | 55.0% |
| List every fact | 82.8% | 77.6% | 69.5% | 58.5% | 63.2% | 80.0% |
| Gemma-4-12B | 82.8% | 85.2% | 84.5% | 82.7% | 85.7% | 82.5% |

## Text and system

| | |
| :--- | :--- |
| Written items that match the measured facts (3 unseen domains, 2,341 items, independent judge) | 99.70% |
| Explanations flagged by the checker | 6.5% of 600 |
| …fixed by the single retry | 41% of flagged |
| …replaced by the safe template | 3.8% of 600 |
| Abstains on pure-noise inputs | 14 of 15 |
| Self-explaining models that changed their own decision when asked to explain | Qwen3.5-9B 21%, Gemma-4-12B 16% |
| End-to-end latency, one case, RTX PRO 6000 | median 3.1 s, 95th percentile 6.0 s |
| Peak GPU memory | 25.3 GiB (21.4 GiB without compiled generation) |

## Caveats on the benchmark itself

- Cases are synthetic and templated. Results say how the systems behave on this construction, not on your data.
- The "opposite value" used for ground truth is chosen by the benchmark generator. A different choice of replacement value would label some facts differently.
- Ground truth depends on the hardware: active/inactive labels differed in 23 of 600 test cases between two GPU types.
- The matcher that maps free-text explanations of competing systems to facts failed its formal quality gate. It does not enter the `mneme-d1` versus fact-list comparison (both are deterministic there); it does affect the other columns, so read them as approximate.
- The test split has been opened and must not be reused as a held-out set.
