"""Run the reproducible temporal benchmark and write metrics JSON."""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import platform
from importlib.metadata import PackageNotFoundError, version
from graphguard.data import generate_synthetic, load_transactions, prepare_data
from graphguard.evaluation import evaluate_predictions, threshold_from_validation
from graphguard.graph import build_temporal_edges
from graphguard.models.baselines import fit_baselines
from graphguard.models.gnn import fit_gnn, pyg_available

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def run(path=None, output="reports/metrics.json", seed=42, include_gnn=True):
    frame = load_transactions(path) if path else generate_synthetic(seed=seed)
    data = prepare_data(frame)
    packages = {}
    for package in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "torch-geometric", "shap"):
        try: packages[package] = version(package)
        except PackageNotFoundError: packages[package] = None
    result = {"dataset": "user-provided" if path else "synthetic demonstration data",
              "seed": seed,
              "n_rows": len(frame), "fraud_rate": float(data.y.mean()),
              "split_sizes": {"train": len(data.train_idx), "validation": len(data.val_idx), "test": len(data.test_idx)},
              "protocol": {"split": "chronological 65/15/20", "threshold": "validation F1 maximum",
                           "graph_lookback_days": 90, "graph_max_neighbors_per_relation": 5,
                           "graph_edges": "past to future; train-node loss only"},
              "environment": {"python": platform.python_version(), "packages": packages},
              "models": {}, "skipped": []}
    fitted = fit_baselines(data.x, data.y, data.train_idx, seed)
    if "XGBoost" not in fitted:
        result["skipped"].append({"models": ["XGBoost"], "reason": "xgboost is not installed"})
    for name, model in fitted.items():
        val_p = model.predict_proba(data.x[data.val_idx])[:, 1]
        threshold = threshold_from_validation(data.y[data.val_idx], val_p)
        test_p = model.predict_proba(data.x[data.test_idx])[:, 1]
        result["models"][name] = evaluate_predictions(data.y[data.test_idx], test_p, threshold)
        logging.info("%s evaluated on held-out temporal test", name)
    if include_gnn:
        if not pyg_available():
            reason = "PyTorch/PyTorch Geometric could not be imported; install project dependencies and verify the local PyTorch runtime"
            result["skipped"].append({"models": ["GCN", "GraphSAGE", "GAT"], "reason": reason})
        else:
            edges = build_temporal_edges(data.frame, data.time_column)
            for kind in ("GCN", "GraphSAGE", "GAT"):
                _, probs, details = fit_gnn(kind, data.x, edges, data.y, data.train_idx, data.val_idx, seed)
                threshold = threshold_from_validation(data.y[data.val_idx], probs[data.val_idx])
                result["models"][kind] = evaluate_predictions(data.y[data.test_idx], probs[data.test_idx], threshold)
                result["models"][kind]["training"] = details
                logging.info("%s evaluated on held-out temporal test", kind)
    out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logging.info("Saved metrics to %s", out)
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="CSV path with a binary target column")
    parser.add_argument("--output", default="reports/metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gnn", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output, args.seed, not args.no_gnn), indent=2))
