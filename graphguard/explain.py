"""Model explanations: feature associations/contributions, not causal claims."""
from __future__ import annotations
import numpy as np


def global_importance(model, feature_names, x_sample=None, y_sample=None, max_features=20):
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        method = "model feature importance"
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_)[0])
        method = "absolute logistic-regression coefficient (scaled feature space)"
    else:
        if x_sample is None or y_sample is None:
            raise ValueError("Permutation importance requires a sample and labels")
        from sklearn.inspection import permutation_importance
        result = permutation_importance(model, x_sample, y_sample, n_repeats=3, random_state=42,
                                        scoring="average_precision", n_jobs=-1)
        values, method = result.importances_mean, "permutation importance (PR-AUC decrease)"
    order = np.argsort(values)[::-1][:max_features]
    return {"method": method, "features": [feature_names[i] for i in order],
            "values": [float(values[i]) for i in order]}


def local_explanation(model, row, feature_names, background=None, max_features=12):
    """Try SHAP for tree models; otherwise explain with model-valid coefficients or ablation."""
    row = np.asarray(row).reshape(1, -1)
    if hasattr(model, "feature_importances_") and background is not None:
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            vals = np.asarray(explainer.shap_values(row))
            if vals.ndim == 3: vals = vals[..., 1]
            vals = vals.reshape(-1)
            return _format(vals, feature_names, "SHAP TreeExplainer; associative, not causal", max_features)
        except Exception:
            # SHAP support varies across tree-library versions. Fall through to an
            # explicitly named one-feature perturbation explanation below.
            pass
    if hasattr(model, "coef_"):
        vals = np.asarray(model.coef_)[0] * row[0]
        return _format(vals, feature_names, "logistic coefficient × scaled input (relative logit contribution)", max_features)
    if background is not None and hasattr(model, "predict_proba"):
        baseline = np.nanmedian(np.asarray(background), axis=0)
        original = float(model.predict_proba(row)[0, 1])
        changes = np.zeros(row.shape[1], dtype=float)
        for i in range(row.shape[1]):
            perturbed = row.copy()
            perturbed[0, i] = baseline[i]
            changes[i] = original - float(model.predict_proba(perturbed)[0, 1])
        return _format(changes, feature_names,
                       "one-feature median replacement sensitivity (probability change; interactions unresolved)", max_features)
    return {"method": "Local explanation unavailable without a compatible SHAP runtime and background sample", "features": [], "values": []}


def _format(values, names, method, limit):
    ix = np.argsort(np.abs(values))[::-1][:limit]
    return {"method": method, "features": [names[i] for i in ix], "values": [float(values[i]) for i in ix]}
