# mneme-d1-bench-v0

Frozen benchmark for explanations of decision models. Synthetic cases in six languages (en, ru, es, de, fr, zh).

| File | Content |
| :--- | :--- |
| `dev.jsonl` | 360 development cases |
| `test.jsonl` | 600 held-out test cases (opened for the final comparison; do not reuse as a held-out set) |
| `calib.jsonl` | 240 calibration cases for the noise thresholds |
| `test_gt_elephant1.jsonl` | Ground truth for elephant-1 on the test split, established by value substitution |
| `tabular_dev.jsonl`, `tabular_test.jsonl` | Tabular versions for the tree-model baseline |
| `frozen_eval_contract.json` | Frozen evaluation settings |
| `manifest.sha256` | Checksums of the data files |

Each case holds an input (`state`), typed questions, and the specification of the planted facts with the values used
to test them. A planted fact is active for a model when replacing its value moves the decision by at least 0.40 in
log-odds, or 0.08 in probability, or changes the top option. See `docs/BENCHMARK.md` for the protocol and the results.
