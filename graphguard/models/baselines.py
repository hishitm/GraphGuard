"""Imbalance-aware tabular benchmark models."""
from __future__ import annotations
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def build_baselines(seed: int = 42):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", solver="liblinear", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=5, learning_rate=.05,
                                           subsample=.85, colsample_bytree=.85, reg_lambda=2,
                                           eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=seed)
    except ImportError:
        pass
    return models


def fit_baselines(x, y, train_idx, seed=42):
    fitted = {}
    for name, model in build_baselines(seed).items():
        if name == "XGBoost":
            positives = max(1, int(y[train_idx].sum()))
            negatives = max(1, len(train_idx) - positives)
            model.set_params(scale_pos_weight=negatives / positives)
        model.fit(x[train_idx], y[train_idx])
        fitted[name] = model
    return fitted
