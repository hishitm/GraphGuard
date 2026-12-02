"""GraphGuard interactive academic demonstration."""
from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from graphguard.data import generate_synthetic, prepare_data, validate_transactions
from graphguard.evaluation import evaluate_predictions, threshold_from_validation
from graphguard.explain import global_importance, local_explanation
from graphguard.graph import build_temporal_edges
from graphguard.models.baselines import build_baselines

st.set_page_config(page_title="GraphGuard | Fraud Research", page_icon="🕸️", layout="wide")
st.markdown("<style>.block-container{padding-top:1.6rem}.stMetric{background:#f5f7fb;padding:14px;border-radius:12px}</style>", unsafe_allow_html=True)
st.title("GraphGuard")
st.caption("Temporal graph learning for transaction fraud research · Academic prototype · Synthetic demo data by default")

with st.sidebar:
    st.header("Data & model")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    model_name = st.selectbox("Tabular model", ["Logistic Regression", "Random Forest", "XGBoost"])
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01)
    st.caption("Threshold is a review setting. Choose it on validation data for experiments.")

try:
    frame = pd.read_csv(uploaded) if uploaded else generate_synthetic()
    info = validate_transactions(frame)
    data = prepare_data(frame)
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.info("CSV must contain a binary fraud label such as is_fraud. A synthetic dataset is used when no file is uploaded.")
    st.stop()

models = build_baselines()
if model_name not in models:
    st.warning("XGBoost is not installed. Install with `pip install -e .`; showing Logistic Regression instead.")
    model_name = "Logistic Regression"
model = models[model_name]
model.fit(data.x[data.train_idx], data.y[data.train_idx])
probs = model.predict_proba(data.x)[:, 1]
pred = (probs >= threshold).astype(int)
edges = build_temporal_edges(data.frame, data.time_column)

st.warning("Synthetic experiment" if uploaded is None else "Uploaded dataset · verify its provenance and label semantics")
cols = st.columns(5)
cols[0].metric("Transactions", f"{info['rows']:,}")
cols[1].metric("Fraud rate", f"{info['fraud_rate']:.2%}")
cols[2].metric("Missing cells", f"{info['missing_cells']:,}")
cols[3].metric("Temporal graph edges", f"{edges.shape[1]:,}")
cols[4].metric("Model", model_name)

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Data quality")
    st.dataframe(pd.DataFrame({"dtype": frame.dtypes.astype(str), "missing": frame.isna().sum(),
                               "unique": frame.nunique(dropna=True)}), width="stretch")
with right:
    st.subheader("Scored transactions")
    display = data.frame.copy()
    display["fraud_probability"] = probs
    display["flagged"] = pred
    display["split"] = "train"
    display.loc[data.val_idx, "split"] = "validation"
    display.loc[data.test_idx, "split"] = "test"
    st.dataframe(display.loc[pred == 1].sort_values("fraud_probability", ascending=False).head(25),
                 width="stretch", height=370)

st.subheader("Held-out temporal evaluation")
test_p = probs[data.test_idx]
metrics = evaluate_predictions(data.y[data.test_idx], test_p, threshold)
mcols = st.columns(6)
for col, label, key in zip(mcols, ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "False negatives"],
                            ["precision", "recall", "f1", "roc_auc", "pr_auc", "false_negatives"]):
    value = metrics[key]
    col.metric(label, f"{value:.3f}" if isinstance(value, float) else str(value))
cm = metrics["confusion_matrix"]
fig_cm = px.imshow(cm, text_auto=True, x=["Predicted legitimate", "Predicted fraud"],
                   y=["Actual legitimate", "Actual fraud"], color_continuous_scale="Blues", aspect="auto")
fig_cm.update_layout(title="Confusion matrix · test split", coloraxis_showscale=False)
st.plotly_chart(fig_cm, width="stretch")
with st.expander("Inspect false positives and false negatives", expanded=False):
    test_errors = data.frame.iloc[data.test_idx].copy()
    test_errors["actual"] = data.y[data.test_idx]
    test_errors["fraud_probability"] = test_p
    test_errors["predicted"] = (test_p >= threshold).astype(int)
    test_errors["error_type"] = "correct"
    test_errors.loc[(test_errors.actual == 0) & (test_errors.predicted == 1), "error_type"] = "false positive"
    test_errors.loc[(test_errors.actual == 1) & (test_errors.predicted == 0), "error_type"] = "false negative"
    errors_only = test_errors[test_errors.error_type != "correct"].sort_values("fraud_probability", ascending=False)
    st.dataframe(errors_only, width="stretch")
st.caption("This dashboard fits the selected model on the training window; it reports metrics only on the later test window. Metrics describe synthetic data unless a file was uploaded.")

with st.expander("Compare available tabular models", expanded=False):
    st.write("Each model uses the same chronological split; thresholds are selected independently on validation F1.")
    if st.button("Run tabular comparison", key="compare_models"):
        comparison = []
        for compare_name, compare_model in build_baselines().items():
            compare_model.fit(data.x[data.train_idx], data.y[data.train_idx])
            vp = compare_model.predict_proba(data.x[data.val_idx])[:, 1]
            cut = threshold_from_validation(data.y[data.val_idx], vp)
            tp = compare_model.predict_proba(data.x[data.test_idx])[:, 1]
            row = evaluate_predictions(data.y[data.test_idx], tp, cut)
            comparison.append({"model": compare_name, **{k: row[k] for k in ["threshold", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_positives", "false_negatives"]}})
        comparison_df = pd.DataFrame(comparison).sort_values("pr_auc", ascending=False, na_position="last")
        st.dataframe(comparison_df, width="stretch")

st.subheader("Why was this transaction flagged?")
flagged_ids = list(display.index[pred == 1])
if flagged_ids:
    selected = st.selectbox("Transaction row", flagged_ids, format_func=lambda i: f"row {i} · score {probs[i]:.3f}")
    explanation = local_explanation(model, data.x[selected], data.feature_names, data.x[data.train_idx][:100])
    if explanation["features"]:
        st.caption(explanation["method"] + " · explanatory association, not a causal explanation")
        st.plotly_chart(px.bar(x=explanation["values"], y=explanation["features"], orientation="h", title="Local feature contribution / SHAP"), width="stretch")
    else:
        st.info(explanation["method"])
else:
    st.info("No rows exceed the current threshold.")

st.subheader("Transaction network")
if edges.shape[1]:
    # Show a compact, recent subgraph around the highest-scoring nodes.
    chosen = set(np_idx for np_idx in sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:50])
    visible = [(int(s), int(t)) for s, t in edges.T if int(s) in chosen or int(t) in chosen]
    nodes = sorted(set(chosen.intersection({n for e in visible for n in e})))
    if visible and nodes:
        pos = {node: (float(pd.to_numeric(pd.Series([data.frame.iloc[node].get("amount", 0)]), errors="coerce").fillna(0).iloc[0]), float(probs[node])) for node in nodes}
        fig = go.Figure()
        for s, t in visible[:500]:
            if s in pos and t in pos:
                fig.add_trace(go.Scatter(x=[pos[s][0], pos[t][0]], y=[pos[s][1], pos[t][1]], mode="lines",
                                         line=dict(color="#b8c3d1", width=1), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
                                 marker=dict(size=10, color=[probs[n] for n in nodes], colorscale="YlOrRd", showscale=True),
                                 text=[f"row {n}; probability {probs[n]:.3f}" for n in nodes], hovertemplate="%{text}<extra></extra>", name="transaction"))
        fig.update_layout(title="Past → future entity links · selected high-score nodes", xaxis_title="Amount", yaxis_title="Fraud score", height=450)
        st.plotly_chart(fig, width="stretch")
    else: st.info("No visible edges for the selected nodes.")
else: st.info("No entity-based edges found in the uploaded table.")

st.subheader("Global feature importance")
try:
    imp = global_importance(model, data.feature_names, data.x[data.val_idx], data.y[data.val_idx])
    st.caption(imp["method"])
    st.plotly_chart(px.bar(x=imp["values"][::-1], y=imp["features"][::-1], orientation="h"), width="stretch")
except Exception as exc: st.info(f"Feature importance unavailable: {exc}")
st.caption("The dashboard compares tabular baselines interactively. Run `python scripts/run_experiment.py` for reproducible GCN, GraphSAGE and GAT evaluation when PyTorch Geometric is installed.")
