# Contributing

GraphGuard is an academic research prototype. Contributions should preserve clear dataset provenance, label semantics, and leakage-aware evaluation.

## Before opening a pull request

1. Keep raw datasets, credentials, model artifacts, and private data out of Git. Check each dataset's terms before using or publishing it.
2. Add or update tests when changing preprocessing, temporal splits, graph edges, or metrics.
3. Run `python -m pytest -q` and `ruff check .` locally when available.
4. For any new experiment, record the source revision, transformation, split boundaries, seed, model settings, threshold policy, metrics, and limitations. Do not compare runs with different protocols as if they were controlled comparisons.
5. Describe whether reported results are synthetic or sourced from a public dataset. Avoid claims of production readiness or causal explanations.

## Development setup

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
```

Install `.[dev,gnn]` to work on the PyTorch Geometric models. The hosted dashboard does not require the GNN extra.
