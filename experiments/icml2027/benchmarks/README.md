# Benchmark metadata

[Registry](registry.json) · [Research protocol](../../../PLAN.md)

The source inventory covers 20 suites from 19 dataset or generator repositories. ARC Easy and Challenge share one dataset revision. Each entry specifies an immutable source revision, a scorer repository and revision, an entry point and a SHA-256 digest of that file. Eight unique scorer entry points were checked against their Git object IDs. Only repository metadata, dataset cards, public documentation and scorer source were used. No task example, answer, prompt export or test result was read.

## What the pins cover

- [RULER](https://github.com/NVIDIA/RULER) must be generated under the pinned code, tokenizer and length schedule. [LongBench and LongBench v2](https://github.com/THUDM/LongBench), [BABILong](https://github.com/booydar/babilong) and [NoLiMa](https://github.com/adobe-research/NoLiMa) retain separate scoring conventions. A model trained at 524K does not extend any external suite's native scope.
- The choice tasks use zero-shot, literal label candidates scored by summed conditional log probability in the internal panel. Report the label format and prompt hash. Use each task's official presentation and normalization for any separately reported official score. Pin the exact [evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness) task configuration and transitive scorer dependencies in the final environment. The common metrics file is only an entry-point checksum.
- GSM8K, MATH-500 and [CMATH](https://github.com/XiaoMi/cmath) require frozen answer extraction, stopping rules and normalization. The 5,000-question MATH test split cannot stand in for MATH-500. C-Eval uses labeled validation and must be reported as validation.
- [HumanEval+](https://github.com/evalplus/evalplus) requires a separate isolated execution environment with resource limits and no network. The training process and the benchmark adapter must never run generated code.

## Release boundary

This is an inventory of source versions and candidate budgets. All `count`, `export_sha256` and `template_sha256` fields remain null. `expected_rows` records dataset-card counts before filtering wherever available. An independent, authorized lock must commit the split, template, export digest, actual denominator, tokenizer, generation settings, versioned scorer environment, exclusions and contamination audit before any benchmark run. Keep answer keys out of the prompts and score outputs separately. Report failed tasks and missing runs explicitly.

```bash
PYTHONPATH=experiments/icml2027 python -m benchmarks.verify
```

With pre-staged scorer source, add `--scorers DIR` to verify `DIR/<revision>/<entrypoint>` without importing the files. The checks make no network requests and cannot authorize an evaluation.

The [paired review](../benchmark_review/README.md) preflights nominated models and the complete long-benchmark panel before access. It reports prompt-budget curves separately from evidence distance. It requires independently approved inputs and authorizes no data release.
