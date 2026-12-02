# GraphGuard

**Graph neural network research for financial transaction fraud detection.** GraphGuard is a reproducible academic research prototype, not a production fraud decision system. It includes a deterministic synthetic demo dataset, a temporal feature pipeline, tabular baselines, temporal entity graphs, optional PyTorch Geometric models, evaluation, explanations and a Streamlit dashboard.

[![CI](https://github.com/hishitm/GraphGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/hishitm/GraphGuard/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Live demo](https://img.shields.io/badge/demo-live-2ea44f)](https://graphguard-research.onrender.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Live demo:** [graphguard-research.onrender.com](https://graphguard-research.onrender.com/) · **Research notes:** [experiment log](docs/EXPERIMENT_LOG.md) · **Methodology:** [leakage and evaluation protocol](docs/METHODOLOGY.md)

## Research question

**Do temporal links between transactions that share entities improve fraud ranking over tabular baselines when evaluation follows time?** The project implements the data and model pipeline needed to investigate this question. A graph-based gain is a hypothesis to test, not an assumed outcome.

> **Data honesty:** `data/sample_transactions.csv` is wholly synthetic and deliberately contains a learnable planted fraud signal. Its metrics are only a software demonstration. No real-world performance is claimed. The repository does not include licensed IEEE-CIS data or model results from that dataset.

## Quick start

Python 3.10+ is required. From this folder:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
streamlit run app.py
```

Install the research GNN extra when you want to train the graph models:

```bash
pip install -e ".[dev,gnn]"
```

Run the reproducible experiment and write metrics to `reports/metrics.json`:

```bash
python scripts/run_experiment.py
python scripts/run_experiment.py --data data/your_transactions.csv --output reports/your_metrics.json
```

The experiment selects a decision threshold using validation data and evaluates once on the later test window. Results name the data source and missing optional GNN capability explicitly. Re-run after changing code, random seed, feature choices or thresholds; do not compare metrics without recording these settings.

The synthetic six-model smoke experiment is recorded in `reports/synthetic_metrics_full.json`. It uses one seed and a 240-row temporal test window; the fraud count is intentionally small, so treat it as evidence that the experiment code runs rather than as a model-quality comparison. A separate three-day sample from the Fraud Detection Handbook simulator was checked end to end; its data provenance, split, graph, metrics and caveats are recorded in the [experiment log](docs/EXPERIMENT_LOG.md). The project does not claim real-world fraud-detection performance.

## Architecture

```mermaid
flowchart LR
  A[CSV / synthetic generator] --> B[Validation and timestamp ordering]
  B --> C[Train-only imputation and encoding]
  B --> D[Past-to-future entity graph]
  C --> E[LR / RF / XGBoost]
  C --> F[GCN / GraphSAGE / GAT]
  D --> F
  E --> G[Validation threshold selection]
  F --> G
  G --> H[Temporal test metrics and error analysis]
  H --> I[Streamlit + Plotly dashboard]
  E --> J[Feature explanations]
  F --> K[Graph neighborhood visualization]
```

## Research design and safeguards

### Data pipeline

`graphguard.data` checks for a binary target, identifies a supported timestamp, rejects malformed times and reports missingness. It orders records chronologically, creates hour/weekday/weekend features for calendar timestamps and `log1p(amount)`, and fits imputers, scaling and one-hot encoding on the earliest training partition only. It does not derive clock-of-day features from IEEE-CIS's relative `TransactionDT`. Labels, transaction IDs and recognized entity IDs are excluded from tabular predictors. Unknown categories in later windows are safely ignored.

Default splits are 65% earliest train, 15% following validation and 20% latest test. If there is no recognized time column, current behavior preserves input order; sort the input by event time before uploading and document that choice. This is a temporal rather than random split, but does not guarantee independence between customers across windows.

### Graph construction and leakage boundary

`graphguard.graph.build_temporal_edges` links a transaction to at most five prior transactions sharing one or more configured identifiers (card, device, merchant, IP, address), within a 90-day lookback. Edges point strictly from earlier to later records. The target is never read by the graph builder, and the GNN loss is computed only on training nodes. Validation/test nodes may receive messages from earlier feature vectors, matching a history-available-at-score-time setting. No labels are propagated. Graph inputs are recomputed from the uploaded table and currently use a fixed lookback and neighbor cap.

These safeguards reduce direct target leakage; they do not solve every temporal evaluation issue. Repeated entities can span splits, labels may arrive with delay, and the fixed event-time graph cannot represent late-arriving records. A rigorous deployment simulation should define label maturity, entity availability, event-time vs processing-time, and retraining cadence before splitting.

### Models

| Model | Purpose and method |
|---|---|
| Logistic Regression | Transparent linear tabular baseline; class-weighted loss and scaled inputs. |
| Random Forest | Nonlinear bagged-tree baseline; balanced bootstrap weights. |
| XGBoost | Gradient-boosted tree benchmark; positive-class scaling. Optional at runtime if the package is unavailable. |
| GCN | Two graph convolution layers aggregate normalized neighbor representations. |
| GraphSAGE | Two neighborhood aggregation layers; inductive feature-based representation. |
| GAT | Multi-head attention over neighbors followed by an attention output layer. |

The GNNs use two message-passing layers, 64 hidden dimensions, dropout, AdamW and weighted binary cross-entropy. Early stopping monitors validation loss; only train nodes contribute to the optimization loss. Current implementation runs full-batch, so memory grows with node and edge count. It is intended for moderate research datasets, not streaming scale.

### Evaluation

Metrics include precision, recall, F1, ROC-AUC, average precision (PR-AUC), confusion matrix, false positives, false negatives and sample count. The default threshold is chosen to maximize validation F1; report the operational cost assumptions if selecting a different threshold. ROC-AUC and PR-AUC are ranking measures and do not establish calibrated probabilities. For severe imbalance, PR-AUC should be read alongside prevalence and a stated alert budget. Error rows should be manually inspected in context, never treated as adjudicated ground truth.

## Dataset acquisition

### Run immediately

The checked-in `data/sample_transactions.csv` has 1,200 deterministic synthetic records with card/device/merchant/IP identifiers, event times, amounts, missing values and a binary label. Regenerate it with `python scripts/generate_sample.py` (seed 42). It contains planted patterns by design.

### IEEE-CIS Fraud Detection

The IEEE-CIS competition data is provided through Kaggle and requires a Kaggle account plus acceptance of that dataset's terms. GraphGuard does not bundle it and does not need private credentials. Download using Kaggle's official CLI after completing the competition access flow:

```bash
pip install kaggle
kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee_cis
python -c "import zipfile; zipfile.ZipFile('data/raw/ieee_cis/ieee-fraud-detection.zip').extractall('data/raw/ieee_cis')"
```

The transaction file contains the `isFraud` target; `TransactionDT` is a relative time offset. For identity relations, merge the optional identity file on `TransactionID` using a left join. For example:

```python
import pandas as pd
tx = pd.read_csv("data/raw/ieee_cis/train_transaction.csv")
identity = pd.read_csv("data/raw/ieee_cis/train_identity.csv")
frame = tx.merge(identity, on="TransactionID", how="left", validate="one_to_one")
frame.to_csv("data/processed/ieee_train_joined.csv", index=False)
```

`isFraud` and `TransactionDT` are recognized automatically. Known card/address columns (`card1`, `addr1`, `addr2`) form graph relations and are withheld from the tabular feature matrix. Start with a documented subset when working on a memory-limited computer; do not merge competition test rows into supervised evaluation because labels are withheld. Keep Kaggle's terms attached to the data and do not commit downloaded files.

## Explainability

The dashboard shows tree feature importance or absolute standardized logistic coefficients globally. For tree models it attempts SHAP TreeExplainer for an individual prediction; if the installed tree/SHAP versions are incompatible, it falls back to one-feature median replacement sensitivity. Logistic explanations use coefficient × standardized input as relative logit contribution. SHAP is optional. These are model explanations/associations, not causal explanations and not proof that a transaction is fraudulent. GNN neighborhood plots show linked prior transactions and scores but do not attribute causal influence. Attention weights should also not be assumed to be explanations.

## Dashboard

`streamlit run app.py` provides CSV upload, data-quality summary, thresholded scores, a suspicious-row table, held-out temporal metrics and confusion matrix, local/global feature explanations, and an interactive entity-link view. No uploaded files are persisted by the app. The included dashboard applies the selected tabular model; use the experiment script for the full baseline and GNN benchmark.

### Render deployment

The hosted dashboard uses the core dependency set so it does not install Torch/PyG just to serve the web UI. After pushing this project to a GitHub, GitLab, or Bitbucket repository, create a Render **Web Service** from that repository with:

- Build command: `pip install -r requirements-dashboard.txt`
- Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
- Health check path: `/_stcore/health`

The sample dataset is included, and no environment secrets or database are required. The research GNN training extra remains available locally with `pip install -e ".[dev,gnn]"`; the hosted UI currently scores the tabular models and does not train GNNs on the service.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests cover deterministic sample generation, train-only temporal preparation, target/entity exclusion, temporal edge direction and label independence, and evaluation behavior. They are software checks, not evidence of fraud-detection quality. GitHub Actions runs the existing test suite on supported Python versions for pushes and pull requests.

## Limitations

- Synthetic labels are rule-generated and easier than real adversarial fraud; synthetic scores are not transferable.
- IEEE-CIS entity columns are partial identity proxies and the competition label/collection process may introduce selection and temporal biases.
- Current GNNs are full-batch and one shared edge graph; there is no relation-specific message passing, neighbor sampling, calibration, drift monitoring or online inference service.
- Validation threshold selection can overfit a small validation fraud count.
- Missing values are imputed; missingness can itself be informative and may need explicit indicators.
- No causal inference, human adjudication interface, privacy review, fairness audit, regulatory assessment or production controls are included.
- Fraud predictions can harm legitimate customers. This code is not suitable for autonomous financial decisions.

## Project materials

- [Experiment log](docs/EXPERIMENT_LOG.md): dataset provenance, transformations, measured runs and interpretation.
- [Methodology](docs/METHODOLOGY.md): temporal splits, graph construction and class-imbalance protocol.
- [Dataset notes](docs/DATASET.md): sample data and acquisition guidance.
- [Contribution guide](CONTRIBUTING.md): expectations for reproducibility and data handling.
- [Citation metadata](CITATION.cff): repository citation details.

The source code is licensed under MIT. Dataset terms are separate; the repository does not bundle IEEE-CIS or other restricted third-party raw data.

## Suggested 15–25 page research report

1. Abstract and research question (1 page)
2. Fraud detection setting, class imbalance and temporal constraints (2 pages)
3. Related work and graph-learning foundations (3–4 pages)
4. Dataset provenance, licensing, label semantics and exploratory data quality (2 pages)
5. Leakage-aware temporal split and graph construction (3 pages)
6. Baseline and GNN architectures, objectives and training configuration (3 pages)
7. Evaluation protocol, threshold policy and statistical uncertainty (2 pages)
8. Results: ranking, operating points, confusion/error slices and ablations (3–4 pages)
9. Explainability, limitations, ethics and deployment boundary (2 pages)
10. Conclusion, reproducibility checklist and appendices (1–2 pages)

Only include results generated and independently checked for the chosen real dataset; clearly label synthetic runs. Report random seeds, sample counts, software versions, split dates, graph parameters, class prevalence and confidence intervals. A useful next experiment is a plain tabular vs. graph ablation under identical temporal splits and thresholds, plus multiple temporal backtests.

## Genuine references

1. Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” *International Conference on Learning Representations (ICLR)*, 2017. [OpenReview paper](https://openreview.net/forum?id=SJU4ayYgl) · [arXiv:1609.02907](https://arxiv.org/abs/1609.02907).
2. Will Hamilton, Zhitao Ying and Jure Leskovec. “Inductive Representation Learning on Large Graphs.” *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 1024–1034. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html).
3. Petar Veličković et al. “Graph Attention Networks.” *International Conference on Learning Representations (ICLR)*, 2018. [OpenReview paper](https://openreview.net/forum?id=rJXMpikCZ).
4. IEEE Computational Intelligence Society, “IEEE-CIS Fraud Detection,” Kaggle competition dataset and rules. [Dataset page](https://www.kaggle.com/competitions/ieee-fraud-detection/data) (access and use subject to Kaggle competition terms).

## Screenshots

The dashboard is interactive; its displayed values depend on the selected input and model. To capture a current screenshot, run the app locally and use your operating system's screenshot tool. Do not present a synthetic-data screenshot as a real-data result.
