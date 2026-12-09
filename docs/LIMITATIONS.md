[Model card](https://huggingface.co/TheRofli/mneme-d1) · [Technical report](TECHNICAL_REPORT.md) · [Benchmark](BENCHMARK.md) · [Limitations](LIMITATIONS.md) · [Code](https://github.com/TheRofli/mneme-d1)

# Limitations

## The main claim was not confirmed

The project set out to show that explanations built from measurement are more correct than plausible ones. On the held-out test this was **not confirmed**: on disputed decisions `mneme-d1` was correct in 60.6% of cases against 71.7% for a baseline that simply lists every domain fact (p = 0.0016), and 84.0% for Gemma-4-12B explaining its own decisions.

What was confirmed is narrower: `mneme-d1` is the system least likely to name a fact that does not move the model (28% against 56–100%), it holds up when plausible facts turn out to be irrelevant (48% on mixed cases against 9% for the same model explaining itself), it abstains on noise, and it never changes the decision it explains.

## Known failure modes

- **Missed factors.** Influence is measured by removing a fragment. Removing a line moves the model about three times less than changing its value, so real factors sometimes stay under the noise threshold. In 19% of disputed test cases the explanation contained none of the active facts.
- **Interface fields named as reasons.** Removing a bookkeeping field can shift the model even though changing its value does not. 17% of disputed explanations cite such a field.
- **Languages.** Correctness is about 75% in English and Russian and 51–55% in Spanish, German, French and Chinese. The template fallback is used mostly in French and Chinese.
- **Joint effects.** Fragments are tested one at a time. A decision that depends on a combination of facts can come back with a "factors shown are not sufficient" note and few or no factors.
- **Format sensitivity.** 11.5% of test decisions (18.7% of disputed ones) change with the order of input fields; these are flagged in the output, not fixed.
- **The checker is formal.** It verifies structure, references, numbers, units, codes and script. It does not verify meaning; rare mistranslations pass it.
- **Slow start.** Loading takes about 5 minutes. With compiled generation (the default) the first explanation took about 7 minutes and later ones about 4 seconds; without compilation the first took 89 seconds and later ones about 11 seconds.

## What the output means

Factors are sensitivities of the decision to parts of the input, measured by intervention on the deciding model. They are not a trace of the model's reasoning, not a causal account of the world, and not a complete list of reasons. "No decisive factors" means no single fragment crossed the threshold, not that the decision has no basis.

## Use

Suitable for triage and routing where a person reviews the outcome and a wrong explanation is cheap: lead prioritisation, support queues, content pre-sorting. Not suitable as the justification for decisions about people's credit, employment, health or legal status. The decision model inherits every limitation and bias of `elephant-1`.

## Evidence limits

All evaluation data is synthetic. There is no evaluation on real business data, no human study of whether the explanations help anyone, and one test split, now opened.
