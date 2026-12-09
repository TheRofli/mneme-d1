[Model card](https://huggingface.co/TheRofli/mneme-d1) · [Technical report](TECHNICAL_REPORT.md) · [Benchmark](BENCHMARK.md) · [Limitations](LIMITATIONS.md) · [Code](https://github.com/TheRofli/mneme-d1)

# mneme-d1: technical report

Gleb Mezin · December 2026

## 1. Summary

`mneme-d1` adds explanations to a decision model without touching its decisions. The decision model is `baselabs/elephant-1` (9B), used unchanged. For a disputed decision the system perturbs the input fragment by fragment, re-asks the model, keeps the fragments whose removal moves the decision above a per-case noise threshold, and has the same weights (with a switchable LoRA adapter) write the result in one of six languages. A deterministic checker validates the text and falls back to a template when it fails.

Result in one paragraph: decisions are bit-identical to `elephant-1`; written text matches the measurements in 99.7% of items; the system names far fewer irrelevant facts than any alternative we tested. The main hypothesis, that measured explanations are more often correct than plausible ones, was not confirmed on the held-out test (60.6% against 71.7% for listing every fact). Sections 5 and 6 explain why and what was tried next.

## 2. Pipeline

1. **Decision.** `elephant-1` served by Flide 0.2.2 in batch-invariant mode. Typed questions (boolean, choice, score); a probability for every option. For choices with three or more options, option-order debiasing with three permutations.
2. **Dispute gate.** Explanations are produced for disputed decisions (small margin between the top two options) or on request.
3. **Measurement.** The input is split into fragments (JSON fields, or sentences for text; long inputs are searched hierarchically). Each fragment is removed in turn and the decision recomputed. Effects are taken on the log-odds scale. A fragment is reported when its effect exceeds a threshold relative to the case's own background noise (rule `relative_bg_cap`, at most 4 factors per side). The same pass yields the contrast "why A and not B", a coverage status (are the shown factors enough to change the decision), and a flag for instability to field order.
4. **Writing.** The measured card goes to the writer: the same `elephant-1` weights plus an unmerged LoRA adapter (r = 32). The adapter is enabled only for the duration of text generation and disabled again before any decision is computed; weights are never merged.
5. **Checking.** A deterministic checker verifies structure, fragment references, numbers, units, codes and script against the card. One targeted retry, then a template rendered directly from the measurements.

One GPU, one copy of the weights, about 25 GiB of memory, about 3 s per explained case.

## 3. Training

Only the writer adapter was trained. 7,200 cards, one third built from real measurements on `elephant-1` and the rest synthetic, in six languages, on domains disjoint from the benchmark; two seeds, three iterations of data and prompt. `elephant-1` was not trained or modified.

## 4. Evaluation design

The benchmark, ground truth and metric are described in [BENCHMARK.md](BENCHMARK.md). Design decisions worth stating here:

- Ground truth is established by *substituting* the value of a planted fact, not by removing it, and separately for each evaluated model.
- The protocol, thresholds and scoring code were frozen in git before the test split was opened.
- The trivial baseline (list every planted fact) was included on purpose, as a floor that any measured explanation should beat.
- Every deviation from the protocol is logged; raw outputs are kept and never overwritten.

## 5. What happened on the test

Overall correctness on disputed decisions: `mneme-d1` 60.6%, fact list 71.7%, Gemma-4-12B self-explanation 84.0% (full table in the benchmark page). The split by case type shows two opposite effects:

- On **mixed** cases (some plausible facts do not move the model) `mneme-d1` reaches 47.8% against 8.7% for the same model explaining itself and 0% for the fact list. This is the behaviour the project was built for.
- On **clean** cases (every plausible fact matters; 72% of disputed cases) it reaches 65.7% against 78–100%.

Analysis of the raw outputs gives two causes for the loss on clean cases, both in the measurement step and not in the text:

1. **Removal is weaker than substitution.** On missed factors, removing the fragment moved the model about three times less than changing its value. In 19% of disputed cases every active fact stayed under the threshold.
2. **Removal has side effects.** Deleting an interface field shifts the model by about 10 probability points on average, although changing the field's value changes nothing. Such fields appear in 17% of disputed explanations. A cap on the noise threshold, tuned tightly on development data, made this worse.

A further finding went against a starting assumption: a capable model's account of its own decision was right 84% of the time on this data. On inputs of this kind, models mostly use the facts that look important.

## 6. Follow-up pilots on opened data

Two pilots tested measurement by substitution with values proposed by a second model ("propose, then verify"): a proposer suggests replacement values for each fragment, `elephant-1` is re-asked with each, and only confirmed fragments are shown.

| Pilot | Proposer | Overall (test) | Clean | Mixed | Interface fields cited |
| :--- | :--- | :-: | :-: | :-: | :-: |
| Release measurer (removal) | none | 60.6% | 65.7% | 47.8% | 16.9% |
| P8 | Qwen3.5-9B, three values | 73.2% | 83.3% | 47.8% | 2.8% |
| P8b | Gemma-4-12B, two opposites and a placebo | 72.3% | 78.5% | 56.5% | not measured |

Both pilots add about 12 points over the release measurer and remove the interface-field problem; both land level with the fact list (differences of +1.5 and +0.6 points, not significant) and neither met the pre-registered target. These runs used an already opened test split and are exploratory. The release therefore ships the removal-based measurer that was evaluated under the frozen protocol; substitution is planned for `mneme-d1.1` with a new held-out set.

The pilots also located a limit of this benchmark: its ground truth is tied to the specific replacement value chosen by the generator, so a method that chooses its own values cannot be scored much above about 73% on it, however sound.

## 7. Reproducibility

- `elephant-1` is pinned by revision and verified by SHA-256 on download; the adapter by SHA-256.
- A clean-install check on a fresh machine reproduced stored decisions and factor sets exactly (12 of 12 cases, six languages, decision drift 0.0).
- Compute: Google Colab, single GPU (A100 or RTX PRO 6000 class).

## 8. Acknowledgements and licences

Built on `elephant-1` by Base Labs (MIT for their modifications), itself post-trained from Qwen3.5-9B (Apache-2.0), and served with Flide. Code and adapter in this repository are Apache-2.0. `mneme-d1` is an independent project, not affiliated with Base Labs or Alibaba.
