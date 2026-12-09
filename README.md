<p align="center">
  <img src="assets/mneme-d1-banner-github-1280x640.png" alt="mneme-d1: explainable decisions" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/TheRofli/mneme-d1"><b>Model</b></a> ·
  <a href="docs/TECHNICAL_REPORT.md"><b>Report</b></a> ·
  <a href="docs/BENCHMARK.md"><b>Benchmark</b></a> ·
  <a href="docs/LIMITATIONS.md"><b>Limitations</b></a>
</p>

# mneme-d1

**Decisions, with measured reasons.**

mneme-d1 (9B parameters) answers typed questions about an input (yes/no, a choice, a score) with a probability for every option. For disputed decisions it writes a short explanation in which every cited fact was tested on the deciding model: the system changes the input, asks the model again, and reports only the parts that moved the decision.

- **Measured, not guessed.** It names an irrelevant fact in 28% of explanations, against 61–90% for other 9B systems.
- **The decision never changes.** Decisions are computed by unchanged [elephant-1](https://huggingface.co/baselabs/elephant-1) weights; the writing adapter is off whenever a decision is computed.
- **One model, six languages.** One 9B checkpoint on one GPU, about 3 seconds per explained decision, in English, Russian, Spanish, German, French and Chinese.

```text
Question   How should sales prioritise this lead?
Decision   cold 81.7%  ·  warm 14.6%  ·  hot 3.7%

FOR
  [F5] The request does not come from a decision maker; it is from an intern
       collecting options.                                        (Δp = +0.451)
  [F4] The budget has not been approved yet; the CFO signs off in the next
       quarter.                                                   (Δp = +0.325)
AGAINST
  [F1] The message states that two vendors are being compared and a quote for
       40 seats is needed before the end of the month.            (Δp = −0.121)
WHY cold, NOT warm
  [F5] The request comes from an intern collecting options, which weakened warm.
```

```text
Question   Which team should handle this ticket?
Decision   retention 54.9%  ·  technical 43.0%  ·  billing 2.2%

FOR
  [F6] Active users have decreased by 45% over three months.      (Δp = +0.212)
AGAINST
  [F1] The export to CSV has been failing since the last update, and the renewal
       is next month while the manager is asking if the tool is still needed.
                                                                  (Δp = −0.123)
  [F3] There is 1 open ticket.                                    (Δp = −0.089)
WHY retention, NOT technical
  [F6] Active users have decreased by 45% over three months.
```

Both are real outputs of the model; the inputs are in the [model card](MODEL_CARD.md).

## Quick start

One GPU with 32 GB of memory or more.

```bash
pip install "mneme-d1[serve] @ git+https://github.com/TheRofli/mneme-d1"
hf download TheRofli/mneme-d1 --local-dir mneme-d1
```

```python
from mneme_d1.pipeline import MnemeD1

m = MnemeD1.load("mneme-d1", "mneme-d1/adapter")

lead = {
    "message": "We are comparing two vendors and need a quote for 40 seats before the end of the month.",
    "company_size": 220, "source": "pricing page",
    "budget": "not approved yet, the CFO signs off in the next quarter",
    "decision_maker": "no, the request comes from an intern collecting options",
    "current_tool": "contract with a competitor runs for 14 more months",
}
triage = {"priority": {"type": "choice",
                       "instructions": "How should sales prioritise this lead?",
                       "criteria": {"hot": "Call today", "warm": "Follow up this week", "cold": "Add to nurture list"}}}

out = m.explain(lead, triage, lang="en", force=True)
print(out["priority"]["probs"])   # the decision
print(out["priority"]["text"])    # the explanation (without force=True only disputed decisions are explained)
m.close()
```

| Call | What it returns |
| :--- | :--- |
| `decide(state, questions)` | Probabilities only. Same result as elephant-1. |
| `explain(state, questions, lang)` | Decides, then explains the questions whose decision is disputed. |
| `explain(..., force=True)` | Explains every question, disputed or not. |

## How it works

1. **Decide.** elephant-1 answers the question and returns a probability for every option.
2. **Measure.** The input is split into fragments (JSON fields or sentences). Each one is removed in turn and the decision is recomputed. A fragment counts as a factor when its effect exceeds the noise threshold of that case.
3. **Write.** The same weights, with a LoRA adapter switched on only for this step, turn the measurements into text.
4. **Check.** A deterministic checker verifies structure, references, numbers, units, codes and script. One retry, then a template built directly from the measurements.

## Results

Decisions are bit-identical to elephant-1, so public decision benchmarks carry over: 62.65 on Jev Decision Index 0.4 and 65.2 on the Artificial Analysis Decision Index replica, as published by Base Labs.

Explanations, on disputed decisions of the held-out test of `mneme-d1-bench-v0` (600 cases, six languages, unseen domains):

| | mneme-d1 | elephant-1 self-explained | Qwen3.5-9B | OpenDecider-9B |
| :--- | :-: | :-: | :-: | :-: |
| Correct explanation, overall | 60.6% | 58.5% | **68.5%** | 63.7% |
| Cites a fact that does not move the model ↓ | **28%** | 90% | 77% | 61% |
| Changes its own decision when asked to explain ↓ | **0%** | n/a | 21% | n/a |
| Mixed cases: some plausible facts are irrelevant | 47.8% | 8.7% | **55.0%** | 45.9% |
| Clean cases: every plausible fact matters | 65.7% | **78.1%** | 74.0% | 71.0% |

A trivial baseline that names every planted fact without looking at the model scores 71.7% overall, above all four systems. The full tables, the protocol and what this means are in the [benchmark](docs/BENCHMARK.md) and [limitations](docs/LIMITATIONS.md) pages.

## Repository

| Path | Content |
| :--- | :--- |
| `src/mneme_d1/pipeline.py` | The public interface: `MnemeD1.load`, `decide`, `explain` |
| `src/mneme_d1/measure`, `selection` | Fragmenting, leave-one-out measurement, factor selection |
| `src/mneme_d1/writer`, `critic` | Card format, writer prompts, deterministic checker, template fallback |
| `src/mneme_d1/experiments` | Evaluation code: benchmark builder, writer training, checker tests, the frozen scorer of the main comparison, pilots |
| `data/frozen/e3_v0` | `mneme-d1-bench-v0`: development, test and calibration splits with checksums |
| `results/` | Metrics of the main comparison, the follow-up pilots and the clean-install checks |
| `docs/` | Technical report, benchmark, limitations |
| `MODEL_CARD.md` | The Hugging Face model card |

## Roadmap

**mneme-d1.1**: measurement by value substitution in place of removal (+12 points of overall correctness in two exploratory runs) and counterfactuals: what to change for the decision to be different.

## License

Code and adapter: [Apache-2.0](LICENSE). elephant-1 keeps its own licences (MIT for Base Labs' modifications, Apache-2.0 for Qwen3.5-9B); see [NOTICE](NOTICE). mneme-d1 is an independent project, not affiliated with Base Labs or Alibaba, and unrelated to Liquid AI's d1 models.

```bibtex
@misc{mezin2026mnemed1,
  title  = {mneme-d1: Decisions, with measured reasons},
  author = {Mezin, Gleb},
  year   = {2026},
  url    = {https://huggingface.co/TheRofli/mneme-d1}
}
```
