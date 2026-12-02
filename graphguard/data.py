"""Dataset loading, deterministic synthetic data, validation and leakage-safe features."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LABEL_CANDIDATES = ("is_fraud", "isFraud", "fraud", "label", "target")
ENTITY_COLUMNS = ("card_id", "device_id", "merchant_id", "ip_subnet", "email_domain", "card1", "addr1", "addr2")
TIME_CANDIDATES = ("timestamp", "transaction_time", "datetime", "date", "TransactionDT")


def parse_time(values: pd.Series, column: str | None = None) -> pd.Series:
    """Parse ISO timestamps or IEEE-CIS TransactionDT (relative seconds)."""
    if column == "TransactionDT" and pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(values, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(values, utc=True, errors="coerce")


def generate_synthetic(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible, explicitly synthetic transaction table."""
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100")
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01", tz="UTC")
    seconds = np.sort(rng.integers(0, 60 * 24 * 3600, n_rows))
    card = rng.integers(0, max(20, n_rows // 8), n_rows)
    device = np.where(rng.random(n_rows) < 0.88, card + 1000, rng.integers(2000, 2200, n_rows))
    merchant = rng.integers(0, 80, n_rows)
    amount = np.exp(rng.normal(3.2, 0.9, n_rows)).clip(1, 4000)
    risky_card = rng.random(n_rows) < 0.07
    fraud_probability = np.clip(0.012 + risky_card * 0.20 + (amount > 500) * 0.035 + (merchant < 5) * 0.02, 0, 0.6)
    label = rng.binomial(1, fraud_probability)
    amount = amount * np.where(label == 1, rng.uniform(1.4, 4.0, n_rows), 1.0)
    frame = pd.DataFrame({
        "transaction_id": [f"tx_{i:06d}" for i in range(n_rows)],
        "timestamp": (start + pd.to_timedelta(seconds, unit="s")).astype(str),
        "amount": amount.round(2),
        "card_id": [f"card_{x:04d}" for x in card],
        "device_id": [f"device_{x:04d}" for x in device],
        "merchant_id": [f"merchant_{x:03d}" for x in merchant],
        "ip_subnet": [f"10.{x // 256}.{x % 256}.0/24" for x in rng.integers(0, 900, n_rows)],
        "channel": rng.choice(["web", "mobile", "pos"], n_rows, p=[0.46, 0.42, 0.12]),
        "country": rng.choice(["DE", "FR", "NL", "US", "GB"], n_rows, p=[0.50, 0.16, 0.12, 0.12, 0.10]),
        "account_age_days": rng.integers(1, 2500, n_rows),
        "is_fraud": label,
    })
    # A small amount of realistic missingness exercises the imputation pipeline.
    missing = rng.choice(n_rows, size=max(1, n_rows // 35), replace=False)
    frame.loc[missing, "account_age_days"] = np.nan
    return frame


def infer_label_column(frame: pd.DataFrame, requested: str | None = None) -> str:
    if requested:
        if requested not in frame:
            raise ValueError(f"Label column {requested!r} is missing")
        return requested
    for name in LABEL_CANDIDATES:
        if name in frame:
            return name
    raise ValueError(f"Could not infer target; provide one of {LABEL_CANDIDATES}")


def validate_transactions(frame: pd.DataFrame, label_column: str | None = None) -> dict:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Input must be a non-empty pandas DataFrame")
    label = infer_label_column(frame, label_column)
    values = set(pd.Series(frame[label]).dropna().unique().tolist())
    if not values.issubset({0, 1, False, True}):
        raise ValueError(f"Target {label!r} must be binary 0/1; got {values}")
    if frame[label].isna().any():
        raise ValueError("Target column contains missing values")
    time_col = next((c for c in TIME_CANDIDATES if c in frame), None)
    if time_col and parse_time(frame[time_col], time_col).isna().any():
        raise ValueError(f"Time column {time_col!r} has unparseable values")
    return {"rows": int(len(frame)), "columns": int(len(frame.columns)), "label": label,
            "fraud_count": int(pd.to_numeric(frame[label]).sum()),
            "fraud_rate": float(pd.to_numeric(frame[label]).mean()),
            "missing_cells": int(frame.isna().sum().sum()), "time_column": time_col}


@dataclass
class PreparedData:
    frame: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    transformer: ColumnTransformer
    label_column: str
    time_column: str | None


def _temporal_order(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, str | None]:
    time_col = next((c for c in TIME_CANDIDATES if c in frame), None)
    work = frame.copy().reset_index(drop=True)
    if time_col and time_col != "TransactionDT":
        work[time_col] = parse_time(work[time_col], time_col)
        order = np.argsort(work[time_col].astype("int64").to_numpy(), kind="stable")
        work = work.iloc[order].reset_index(drop=True)
    else:
        order = np.arange(len(work))
    return work, order, time_col


def _features(frame: pd.DataFrame, label: str, time_col: str | None) -> tuple[pd.DataFrame, list[str]]:
    excluded = {label, "transaction_id", "TransactionID", *ENTITY_COLUMNS}
    if time_col:
        excluded.add(time_col)
    out = frame.drop(columns=[c for c in excluded if c in frame]).copy()
    if time_col:
        ts = frame[time_col]
        out["txn_hour"] = ts.dt.hour
        out["txn_weekday"] = ts.dt.dayofweek
        out["txn_is_weekend"] = (ts.dt.dayofweek >= 5).astype("int8")
    if "amount" in frame:
        amount = pd.to_numeric(frame["amount"], errors="coerce").clip(lower=0)
        out["log_amount"] = np.log1p(amount)
    # All remaining values are transaction-local inputs. No labels or future aggregates enter.
    return out, list(out.columns)


def prepare_data(frame: pd.DataFrame, label_column: str | None = None,
                 train_fraction: float = .65, val_fraction: float = .15) -> PreparedData:
    """Fit transforms on the earliest training window only and return temporal indices."""
    info = validate_transactions(frame, label_column)
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("train_fraction and val_fraction must be positive and sum to less than 1")
    ordered, _, time_col = _temporal_order(frame)
    n = len(ordered)
    a, b = int(n * train_fraction), int(n * (train_fraction + val_fraction))
    if min(a, b-a, n-b) < 1:
        raise ValueError("Dataset is too small for requested splits")
    raw_x, _ = _features(ordered, info["label"], time_col)
    numeric = list(raw_x.select_dtypes(include=[np.number]).columns)
    categorical = [c for c in raw_x if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                                ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                                                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical))
    transformer = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    x = np.asarray(transformer.fit(raw_x.iloc[:a]).transform(raw_x), dtype=np.float32)
    y = pd.to_numeric(ordered[info["label"]]).to_numpy(dtype=np.int64)
    names = list(transformer.get_feature_names_out())
    return PreparedData(ordered, x, y, names, np.arange(0, a), np.arange(a, b), np.arange(b, n), transformer,
                        info["label"], time_col)


def load_transactions(path_or_buffer, label_column: str | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path_or_buffer)
    validate_transactions(frame, label_column)
    return frame
