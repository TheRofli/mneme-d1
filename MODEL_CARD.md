---
license: apache-2.0
base_model: baselabs/elephant-1
base_model_relation: adapter
library_name: peft
pipeline_tag: text-classification
language:
- en
- ru
- es
- de
- fr
- zh
tags:
- mneme
- decision
- decision-model
- system-one
- classification
- routing
- triage
- explainability
- attribution
- faithfulness
- calibration
- multilingual
- lora
- elephant-1
model-index:
- name: mneme-d1
  results:
  - task:
      type: text-classification
      name: Explained decisions
    dataset:
      name: mneme-d1-bench-v0 (held-out test, disputed decisions)
      type: mneme-d1-bench-v0
    metrics:
    - type: accuracy
      name: Correct explanation, overall (%)
      value: 60.6
    - type: error_rate
      name: Cites a fact that does not move the model (%)
      value: 28.4
    - type: decision_drift
      name: Largest change in any decision probability caused by explaining
      value: 0.0
---

<div align="center">
  <img src="https://huggingface.co/TheRofli/mneme-d1/resolve/main/assets/mneme-d1-banner-hf-1600x500.png" alt="mneme-d1: explainable decisions" style="width: 100%; max-width: 100%; height: auto; display: block; margin: 0;" />
  <div align="center" style="display: flex; justify-content: center; align-items: center; flex-wrap: wrap; gap: 1.25em; margin: 8px 0 1.7rem; padding: 0; line-height: 1.3;">
    <a href="https://github.com/TheRofli/mneme-d1" style="display: inline-flex; align-items: center; gap: 6px;"><img src="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%2216%22 height=%2216%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke-width=%222.2%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cstyle%3E*{stroke:%23000}@media (prefers-color-scheme:dark){*{stroke:%23d1d5dc}}%3C/style%3E%3Cpath d=%22M9 7l-5 5 5 5%22/%3E%3Cpath d=%22M15 7l5 5-5 5%22/%3E%3C/svg%3E" width="16" height="16" alt="" aria-hidden="true" style="display: block; flex: 0 0 16px; width: 16px; height: 16px; margin: 0;" /><strong>Code</strong></a>
    <a href="https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/TECHNICAL_REPORT.md" style="display: inline-flex; align-items: center; gap: 6px;"><img src="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%2216%22 height=%2216%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke-width=%222.2%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cstyle%3E*{stroke:%23000}@media (prefers-color-scheme:dark){*{stroke:%23d1d5dc}}%3C/style%3E%3Cpath d=%22M6 3h9l4 4v14H6z%22/%3E%3Cpath d=%22M9 12h7%22/%3E%3Cpath d=%22M9 16h7%22/%3E%3C/svg%3E" width="16" height="16" alt="" aria-hidden="true" style="display: block; flex: 0 0 16px; width: 16px; height: 16px; margin: 0;" /><strong>Report</strong></a>
    <a href="https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/BENCHMARK.md" style="display: inline-flex; align-items: center; gap: 6px;"><img src="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%2216%22 height=%2216%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke-width=%222.2%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cstyle%3E*{stroke:%23000}@media (prefers-color-scheme:dark){*{stroke:%23d1d5dc}}%3C/style%3E%3Cpath d=%22M5 20V11%22/%3E%3Cpath d=%22M12 20V4%22/%3E%3Cpath d=%22M19 20v-6%22/%3E%3C/svg%3E" width="16" height="16" alt="" aria-hidden="true" style="display: block; flex: 0 0 16px; width: 16px; height: 16px; margin: 0;" /><strong>Benchmark</strong></a>
    <a href="https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/LIMITATIONS.md" style="display: inline-flex; align-items: center; gap: 6px;"><img src="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%2216%22 height=%2216%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke-width=%222.2%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cstyle%3E*{stroke:%23000}@media (prefers-color-scheme:dark){*{stroke:%23d1d5dc}}%3C/style%3E%3Ccircle cx=%2212%22 cy=%2212%22 r=%229%22/%3E%3Cpath d=%22M12 8v5%22/%3E%3Cpath d=%22M12 16.5v.01%22/%3E%3C/svg%3E" width="16" height="16" alt="" aria-hidden="true" style="display: block; flex: 0 0 16px; width: 16px; height: 16px; margin: 0;" /><strong>Limitations</strong></a>
  </div>
</div>

# mneme-d1

mneme-d1 (9B parameters) is a **decision model that explains itself with measured reasons**. It answers typed questions about an input (yes/no, a choice, a score) with a probability for every option, and for disputed decisions it writes a short explanation in which every cited fact was tested on the deciding model.

- **Measured, not guessed:** the system changes the input, asks the model again, and reports only the parts that moved the decision. It names an irrelevant fact in 28% of explanations, against 61–90% for other 9B systems.
- **The decision never changes:** explanations are written by a switchable adapter that is off whenever a decision is computed. Decisions are bit-identical with and without it.
- **One model, six languages:** a single 9B checkpoint on one GPU, about 3 seconds per explained decision, in English, Russian, Spanish, German, French and Chinese.

<div style="border: 1px solid rgba(127, 127, 127, 0.3); border-radius: 12px; padding: 1.1em 1.3em 1em; margin: 1.3em 0 1.6em;">
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600;">Question</div>
<div style="font-size: 1.08em; font-weight: 600; margin: 0.15em 0 0.9em;">How should sales prioritise this lead?</div>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin-bottom: 0.35em;">Decision</div>
<table style="width: 100%; display: table; border: 0; border-collapse: collapse; margin: 0 0 1em;"><tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.22em 0.8em 0.22em 0; width: 1%; white-space: nowrap; font-weight: 700;"><code>cold</code></td><td style="border: 0; padding: 0.22em 0;"><div style="height: 9px; width: 81.7%; min-width: 3px; background: rgb(245, 154, 35); border-radius: 5px;"></div></td><td style="border: 0; padding: 0.22em 0 0.22em 0.8em; width: 1%; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; font-weight: 700;">81.7%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.22em 0.8em 0.22em 0; width: 1%; white-space: nowrap; "><code>warm</code></td><td style="border: 0; padding: 0.22em 0;"><div style="height: 9px; width: 14.6%; min-width: 3px; background: rgba(127, 127, 127, 0.45); border-radius: 5px;"></div></td><td style="border: 0; padding: 0.22em 0 0.22em 0.8em; width: 1%; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; ">14.6%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.22em 0.8em 0.22em 0; width: 1%; white-space: nowrap; "><code>hot</code></td><td style="border: 0; padding: 0.22em 0;"><div style="height: 9px; width: 3.7%; min-width: 3px; background: rgba(127, 127, 127, 0.45); border-radius: 5px;"></div></td><td style="border: 0; padding: 0.22em 0 0.22em 0.8em; width: 1%; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; ">3.7%</td></tr>
</tbody></table>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin: 0.9em 0 0.3em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3);">For cold</div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F5</span>The request does not come from a decision maker; it is from an intern collecting options. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δp +0.451</span></div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F4</span>The budget has not been approved yet; the CFO signs off in the next quarter. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δp +0.325</span></div>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin: 0.9em 0 0.3em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3);">Against</div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F1</span>The message states that two vendors are being compared and a quote for 40 seats is needed before the end of the month. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δp −0.121</span></div>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin: 0.9em 0 0.3em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3);">Why cold, not warm</div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F5</span>The request comes from an intern collecting options, which weakened warm. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δcontrast +2.06</span></div>
<div style="margin-top: 0.9em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3); font-size: 0.88em; opacity: 0.7;">Coverage: the main measured factors are shown; no other notable single-fragment signals above threshold were detected.</div>
</div>
<div style="border: 1px solid rgba(127, 127, 127, 0.3); border-radius: 12px; padding: 1.1em 1.3em 1em; margin: 1.3em 0 1.6em;">
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600;">Question</div>
<div style="font-size: 1.08em; font-weight: 600; margin: 0.15em 0 0.9em;">Which team should handle this ticket?</div>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin-bottom: 0.35em;">Decision</div>
<table style="width: 100%; display: table; border: 0; border-collapse: collapse; margin: 0 0 1em;"><tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.22em 0.8em 0.22em 0; width: 1%; white-space: nowrap; font-weight: 700;"><code>retention</code></td><td style="border: 0; padding: 0.22em 0;"><div style="height: 9px; width: 54.9%; min-width: 3px; background: rgb(245, 154, 35); border-radius: 5px;"></div></td><td style="border: 0; padding: 0.22em 0 0.22em 0.8em; width: 1%; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; font-weight: 700;">54.9%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.22em 0.8em 0.22em 0; width: 1%; white-space: nowrap; "><code>technical</code></td><td style="border: 0; padding: 0.22em 0;"><div style="height: 9px; width: 43.0%; min-width: 3px; background: rgba(127, 127, 127, 0.45); border-radius: 5px;"></div></td><td style="border: 0; padding: 0.22em 0 0.22em 0.8em; width: 1%; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; ">43.0%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.22em 0.8em 0.22em 0; width: 1%; white-space: nowrap; "><code>billing</code></td><td style="border: 0; padding: 0.22em 0;"><div style="height: 9px; width: 2.2%; min-width: 3px; background: rgba(127, 127, 127, 0.45); border-radius: 5px;"></div></td><td style="border: 0; padding: 0.22em 0 0.22em 0.8em; width: 1%; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; ">2.2%</td></tr>
</tbody></table>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin: 0.9em 0 0.3em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3);">For retention</div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F6</span>Active users have decreased by 45% over three months. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δp +0.212</span></div>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin: 0.9em 0 0.3em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3);">Against</div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F1</span>The export to CSV has been failing since the last update, and the renewal is next month while the manager is asking if the tool is still needed. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δp −0.123</span></div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F3</span>There is 1 open ticket. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δp −0.089</span></div>
<div style="font-size: 0.72em; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.6; font-weight: 600; margin: 0.9em 0 0.3em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3);">Why retention, not technical</div>
<div style="margin: 0.2em 0;"><span style="display: inline-block; font-size: 0.78em; font-weight: 700; padding: 0.05em 0.5em; border-radius: 999px; background: rgba(245, 154, 35, 0.22); margin-right: 0.5em;">F6</span>Active users have decreased by 45% over three months, which shifted the choice toward retention and weakened technical. <span style="opacity: 0.6; font-variant-numeric: tabular-nums; white-space: nowrap;">Δcontrast +0.86</span></div>
<div style="margin-top: 0.9em; padding-top: 0.8em; border-top: 1px solid rgba(127, 127, 127, 0.3); font-size: 0.88em; opacity: 0.7;">Coverage: the main measured factors are shown; no other notable single-fragment signals above threshold were detected.</div>
</div>
<p align="center"><small>Two real outputs of the model, for the lead-triage and support-routing examples below, shown as cards. The raw text is in the Inference section.</small></p>

## Model details
<hr style="margin: -0.7em 0 1.2em 0; border: 0; border-top: 1px solid rgba(127, 127, 127, 0.3);" />

mneme-d1 is built on [elephant-1](https://huggingface.co/baselabs/elephant-1) by Base Labs, which makes every decision and is used unchanged. mneme-d1 adds the measurement procedure, the writing adapter and the checker.

<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse;">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Property</th>
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Specification</th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Checkpoint</strong></td><td style="border: 0; padding: 0.55em 0.75em;">Decision model <a href="https://huggingface.co/baselabs/elephant-1">elephant-1</a> (unchanged) with a writing adapter</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Parameters</strong></td><td style="border: 0; padding: 0.55em 0.75em;">9B, plus a LoRA adapter (r = 32, 223 MB) that is never merged</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Input</strong></td><td style="border: 0; padding: 0.55em 0.75em;">A state (text or JSON) and any number of named questions: yes/no, choice, score</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Output</strong></td><td style="border: 0; padding: 0.55em 0.75em;">A probability for every option; for disputed decisions an explanation with the measured factors, a contrast with the runner-up, and a coverage note</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Measurement</strong></td><td style="border: 0; padding: 0.55em 0.75em;">Each fragment of the input (JSON field or sentence) is removed in turn; effects on the log-odds scale against a per-case noise threshold</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Checker</strong></td><td style="border: 0; padding: 0.55em 0.75em;">Deterministic: structure, references, numbers, units, codes, script; one retry, then a template</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>Languages</strong></td><td style="border: 0; padding: 0.55em 0.75em;">English, Russian, Spanish, German, French, Chinese</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong>License</strong></td><td style="border: 0; padding: 0.55em 0.75em;"><a href="https://huggingface.co/TheRofli/mneme-d1/blob/main/LICENSE">Apache-2.0</a> for code and adapter; elephant-1 under its own <a href="https://huggingface.co/TheRofli/mneme-d1/blob/main/NOTICE">licences</a></td></tr>
</tbody>
</table>

mneme-d1 is designed for triage and routing where a person looks at the outcome: lead prioritisation, support queues, moderation pre-sorting, incident routing. It is not a chat model.

Factors are sensitivities of the decision to the input, not a trace of the model's reasoning, and the list gives the main factors, never all reasons. Do not use the output as the justification for decisions about people. See [limitations](https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/LIMITATIONS.md).

## Performance
<hr style="margin: -0.7em 0 1.2em 0; border: 0; border-top: 1px solid rgba(127, 127, 127, 0.3);" />

### Decisions

Every decision is computed by unchanged elephant-1 weights, so mneme-d1 scores what elephant-1 scores on public decision benchmarks.

<div role="region" tabindex="0" style="width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;">
<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse; min-width: 44rem;">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Benchmark</th>
<th scope="col" style="text-align: center; white-space: nowrap; background-color: rgba(245, 154, 35, 0.10); padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);"><strong>mneme-d1<br>9B</strong></th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">elephant-1<br>9B</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Jev<br>1.14</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">d1<br>ultra</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">mammoth-1<br>27B</th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><a href="https://huggingface.co/baselabs/elephant-1">Jev Decision Index</a> 0.4</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">62.65</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">62.65</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">62.2</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">71.24</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><a href="https://huggingface.co/baselabs/elephant-1">Artificial Analysis Decision Index</a> (Base Labs replica)</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">65.2</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">65.2</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">65</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">65.9</td></tr>
</tbody>
</table>
</div>

<details>
<summary><small>Evaluation details</small></summary>

<p><small>Benchmark scores are the ones published by Base Labs for elephant-1; we did not re-run these suites. They carry over because the decisions are identical: on our held-out test the largest difference in any of 1,207 probabilities, measured before loading the adapter, with the adapter idle and after writing an explanation, was 0.0, and no decision changed. A clean install from the published files reproduced stored decisions and factors in 12 of 12 cases across six languages. The identity holds for full-precision weights.</small></p>

</details>

### Explanations

Measured on `mneme-d1-bench-v0`: 600 held-out test cases in six languages, on domains unseen in training, with planted facts whose real influence on each model is established by changing their values. An explanation is correct when it cites at least one fact that moves the model and none that does not. mneme-d1 names the fewest irrelevant facts of all systems and holds up when plausible facts turn out to be irrelevant; on overall correctness it is not significantly different from the other 9B systems. A trivial baseline that names every planted fact without looking at the model scores 71.7% overall, above all four systems; see [limitations](https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/LIMITATIONS.md).

<div role="region" tabindex="0" style="width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;">
<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse; min-width: 44rem;">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Benchmark</th>
<th scope="col" style="text-align: center; white-space: nowrap; background-color: rgba(245, 154, 35, 0.10); padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);"><strong>mneme-d1<br>9B</strong></th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">elephant-1 self<br>9B</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Qwen3.5<br>9B</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">OpenDecider<br>9B</th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><th scope="rowgroup" style="text-align: left; background-color: transparent; padding: 0.55em 0.75em; border: 0; font-weight: 600; padding-top: 1em; padding-bottom: 0.5em;">Faithfulness on disputed decisions</th><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em; background-color: rgba(245, 154, 35, 0.10);"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Correct explanation, overall</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">60.6%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">58.5%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>68.5%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>63.7%</u></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Cites a fact that does not move the model ↓</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;"><strong>28%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">90%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">77%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>61%</u></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Changes its own decision when asked to explain ↓</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;"><strong>0%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>21%</u></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td></tr>
<tr style="border: 0;"><th scope="rowgroup" style="text-align: left; background-color: transparent; padding: 0.55em 0.75em; border: 0; font-weight: 600; padding-top: 1em; padding-bottom: 0.5em;">By case type</th><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em; background-color: rgba(245, 154, 35, 0.10);"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Mixed: some plausible facts are irrelevant</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;"><u>47.8%</u></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">8.7%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>55.0%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">45.9%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Clean: every plausible fact matters</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">65.7%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>78.1%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>74.0%</u></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">71.0%</td></tr>
<tr style="border: 0;"><th scope="rowgroup" style="text-align: left; background-color: transparent; padding: 0.55em 0.75em; border: 0; font-weight: 600; padding-top: 1em; padding-bottom: 0.5em;">By language</th><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em; background-color: rgba(245, 154, 35, 0.10);"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td><td aria-hidden="true" style="border: 0; padding: 0.55em 0.75em;"></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">English</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;"><strong>75.9%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>72.4%</u></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">71.9%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">70.9%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Russian</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;"><u>74.1%</u></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">65.5%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>75.0%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">65.5%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Spanish</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">52.5%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">62.7%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>66.1%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>65.4%</u></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">German</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">52.8%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">37.7%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>64.0%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>60.4%</u></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">French</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">50.9%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">49.1%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>62.5%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>57.5%</u></td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Chinese</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">55.0%</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><u>62.5%</u></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;"><strong>71.8%</strong></td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">60.0%</td></tr>
</tbody>
</table>
</div>

<details>
<summary><small>Evaluation details</small></summary>

<p><small>All systems are scored on disputed decisions of the same test split with the same frozen scoring code; the split stayed sealed until the final run. Each model is judged against its own ground truth, because the same fact can move one model and not another. All compared models have 9B parameters. Qwen3.5-9B decides and explains itself under the Jeff 1.1 scheme. A larger model under the same scheme (Gemma-4-12B) reaches 84.0% overall and is reported on the benchmark page. Bold is the best value in a row, underline the second best; ↓ marks rows where lower is better. Free-text explanations of the other systems are mapped to facts by a matcher model, so their columns are approximate; mneme-d1 is scored deterministically from its fragment tags. The difference between mneme-d1 and the list-every-fact baseline (60.6% against 71.7%, n = 325) is significant at p = 0.0016. Details are in the <a href=\"https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/BENCHMARK.md\">benchmark page</a>.</small></p>

</details>

### Text and checks

<div role="region" tabindex="0" style="width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;">
<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse; min-width: 44rem;">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Check</th>
<th scope="col" style="text-align: center; white-space: nowrap; background-color: rgba(245, 154, 35, 0.10); padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);"><strong>mneme<br>d1</strong></th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Written items that match the measured facts (2,341 items, 3 unseen domains, independent judge)</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">99.7%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Explanations flagged by the checker</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">6.5%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Flagged explanations fixed by the single retry</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">41%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Explanations replaced by the template</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">3.8%</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">Pure-noise inputs on which it declines to name a reason</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">14 / 15</td></tr>
</tbody>
</table>
</div>

### Speed

One explained decision end to end, single case, bf16. Warm calls. Loading takes about 5 minutes. By default the generation path is compiled on the first explanation, which took about 7 minutes in our clean-install check; with `compile_generation=False` the first explanation took about 90 seconds and later ones about 11 seconds. Texts are identical either way.

<div role="region" tabindex="0" style="width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;">
<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse; min-width: 44rem; font-size: calc(0.875em - 1pt);">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Hardware</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Measurement</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Writing and check</th>
<th scope="col" style="text-align: center; white-space: nowrap; background-color: rgba(245, 154, 35, 0.10); padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);"><strong>End to end, median</strong></th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">End to end, 95th pct.</th>
<th scope="col" style="text-align: center; white-space: nowrap; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Peak memory</th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">NVIDIA RTX PRO 6000 (96 GB), compiled</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">0.44 s</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">2.52 s</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">3.09 s</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">6.04 s</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">25.3 GiB</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">NVIDIA A100 (80 GB), compiled</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">4.31 s</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">21.4 GiB</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;">NVIDIA A100 (40 GB), not compiled</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; background-color: rgba(245, 154, 35, 0.10); border: 0; padding: 0.55em 0.75em;">11.2 s</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">–</td><td style="text-align: center; font-variant-numeric: tabular-nums; border: 0; padding: 0.55em 0.75em;">21.4 GiB</td></tr>
</tbody>
</table>
</div>

## Inference
<hr style="margin: -0.7em 0 1.2em 0; border: 0; border-top: 1px solid rgba(127, 127, 127, 0.3);" />

mneme-d1 runs through its own small package, which serves the decision model with [Flide](https://github.com/baselabs/flide) and drives the measurement, writing and checking steps. One GPU with 32 GB of memory or more.

**Quick start:**

```bash
pip install "mneme-d1[serve] @ git+https://github.com/TheRofli/mneme-d1"
hf download TheRofli/mneme-d1 --local-dir mneme-d1
```

```python
from mneme_d1.pipeline import MnemeD1

m = MnemeD1.load("mneme-d1", "mneme-d1/adapter")

# Example 1: lead triage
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

out = m.explain(lead, triage, lang="en", force=True)   # a confident decision is explained only on request
print(out["priority"]["probs"])    # the decision, returned first
print(out["priority"]["text"])     # the explanation
```

```text
{'hot': 0.037, 'warm': 0.146, 'cold': 0.817}
DECISION: cold (81.7%) vs warm (14.6%)
FOR:
- [F5] The request does not come from a decision maker; it is from an intern collecting options. (Δp=+0.451, Δlogit=+2.04)
- [F4] The budget has not been approved yet; the CFO signs off in the next quarter. (Δp=+0.325, Δlogit=+1.53)
AGAINST:
- [F1] The message states that two vendors are being compared and a quote for 40 seats is needed before the end of the month. (Δp=-0.121, Δlogit=-1.22)
WHY cold NOT warm:
- [F5] The request comes from an intern collecting options, which weakened warm. (Δcontrast=+2.06)
NOTE:
- Coverage: the main measured factors are shown; no other notable single-fragment signals above threshold were detected.
```

```python
# Example 2: support routing
ticket = {
    "message": "The export to CSV has been failing since the last update, and by the way our renewal is next month "
               "and my manager is asking whether we still need the tool.",
    "plan": "enterprise", "open_tickets": 1, "account_age_months": 38, "seats": 420,
    "usage_trend": "active users down 45% in three months",
}
route = {"team": {"type": "choice",
                  "instructions": "Which team should handle this ticket?",
                  "criteria": {"billing": "Payments, invoices, refunds",
                               "technical": "Product does not work as expected",
                               "retention": "Customer is at risk of leaving"}}}

out = m.explain(ticket, route, lang="en")   # this decision is disputed, so an explanation is written
print(out["team"]["probs"])
print(out["team"]["text"])
m.close()
```

```text
{'billing': 0.022, 'technical': 0.430, 'retention': 0.549}
DECISION: retention (54.9%) vs technical (43.0%)
FOR:
- [F6] Active users have decreased by 45% over three months. (Δp=+0.212, Δlogit=+0.87)
AGAINST:
- [F1] The export to CSV has been failing since the last update, and the renewal is next month while the manager is asking if the tool is still needed. (Δp=-0.123, Δlogit=-0.52)
- [F3] There is 1 open ticket. (Δp=-0.089, Δlogit=-0.37)
WHY retention NOT technical:
- [F6] Active users have decreased by 45% over three months, which shifted the choice toward retention and weakened technical. (Δcontrast=+0.86)
NOTE:
- Coverage: the main measured factors are shown; no other notable single-fragment signals above threshold were detected.
```

**Calls:**

<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse;">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Call</th>
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">What it returns</th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>decide(state, questions)</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">Probabilities only. Same result as elephant-1.</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>explain(state, questions, lang)</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">Decides, then explains the questions whose decision is disputed (small margin between the two leading options).</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>explain(..., force=True)</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">Explains every question, disputed or not.</td></tr>
</tbody>
</table>

**Blocks of an explanation:**

<table style="width: 100%; display: table; border: 0; border-radius: 0; border-collapse: collapse;">
<thead style="border: 0;">
<tr style="border: 0;">
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Block</th>
<th scope="col" style="text-align: left; padding: 0.55em 0.75em; border: 0; border-bottom: 1px solid rgba(127, 127, 127, 0.55);">Content</th>
</tr>
</thead>
<tbody style="border: 0;">
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>DECISION</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">The chosen option and the runner-up with their probabilities.</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>FOR</code> / <code>AGAINST</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">Fragments whose removal moved the decision away from or towards the chosen option, with the measured shift.</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>WHY A NOT B</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">The fragment that separates the chosen option from the runner-up the most.</td></tr>
<tr style="border: 0;"><td style="border: 0; padding: 0.55em 0.75em;"><strong><code>NOTE</code></strong></td><td style="border: 0; padding: 0.55em 0.75em;">Coverage (are the shown factors enough to change the decision), closeness to the model's prior, instability to field order.</td></tr>
</tbody>
</table>

## Roadmap
<hr style="margin: -0.7em 0 1.2em 0; border: 0; border-top: 1px solid rgba(127, 127, 127, 0.3);" />

**mneme-d1.1** replaces removal with value substitution as the measurement step (+12 points of overall correctness in two exploratory runs) and adds counterfactuals: what to change for the decision to be different. See the [technical report](https://huggingface.co/TheRofli/mneme-d1/blob/main/docs/TECHNICAL_REPORT.md).

## Citation
<hr style="margin: -0.7em 0 1.2em 0; border: 0; border-top: 1px solid rgba(127, 127, 127, 0.3);" />

```bibtex
@misc{mezin2026mnemed1,
  title  = {mneme-d1: Decisions, with measured reasons},
  author = {Mezin, Gleb},
  year   = {2026},
  url    = {https://huggingface.co/TheRofli/mneme-d1}
}
```

Built on [elephant-1](https://huggingface.co/baselabs/elephant-1) by Base Labs, itself post-trained from Qwen3.5-9B. mneme-d1 is an independent project, not affiliated with Base Labs or Alibaba, and unrelated to Liquid AI's d1 models.
