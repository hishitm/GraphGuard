# Methodology checklist

## Split protocol

Sort by event timestamp and partition contiguously into 65% train, 15% validation and 20% test. Fit imputers, scalers and encoders only on train. Tune thresholds and GNN early stopping using validation only. Freeze these choices before a single test evaluation. For stronger evidence, replace row-fraction boundaries with calendar-time cutoffs and repeat across several rolling origins.

## Graph protocol

Use selected entity fields as relation keys, not label-derived fields. For each node, connect no more than the five most recent earlier transactions per relation within 90 days. Add only earlier-to-later edges. GNN loss uses training labels only, and no label is an input feature. IEEE-CIS `TransactionDT` is treated as a relative elapsed time; do not interpret the UTC anchor as a real clock or timezone. Since GNN libraries can normalize directed edges differently, verify message direction when changing convolution layers. Existing code relies on PyG's source-to-target message flow.

## Class imbalance

Use class weights for linear and forest models and positive-class weighting for XGBoost/GNN loss. Do not apply synthetic oversampling across the temporal boundary. Choose threshold on validation; report precision/recall at that threshold and average precision with test prevalence. In a real study, include alert-volume constraints and confidence intervals.

## Reproducibility

Save command, source identifier, split settings, graph settings, seed, package versions, thresholds and test metrics. Synthetic sample uses seed 42. The command writes JSON output but currently does not save fitted model artifacts or a full environment lockfile.
