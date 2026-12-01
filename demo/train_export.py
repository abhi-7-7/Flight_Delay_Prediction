"""
Reproduce the Phase 1 model pipeline from Notebooks/Preprocessing.ipynb and
Notebooks/02_Model_Application.ipynb, verify test metrics, and export:
  - demo/model.joblib
  - demo/app_data/ lookup files (under 5 MB total)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
FROZEN_THRESHOLD = 0.2611

CATEGORICAL_FEATURES = ["carrier", "origin", "dest_grouped", "flight"]
NUMERIC_FEATURES = [
    "distance",
    "sched_minute",
    "sched_arr_minute",
    "scheduled_origin_hour_count",
    "hour_sin",
    "hour_cos",
    "arr_hour_sin",
    "arr_hour_cos",
    "weekday_sin",
    "weekday_cos",
    "year_day_sin",
    "year_day_cos",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_feature_table(raw: pd.DataFrame):
    """Reproduce Notebooks/Preprocessing.ipynb cell 11 feature engineering."""
    assert len(raw) == 336_776, f"Expected 336,776 raw rows, found {len(raw):,}"
    work = raw.copy()
    work = work.dropna(subset=["year", "month", "day"])
    work["date"] = pd.to_datetime(work[["year", "month", "day"]], errors="coerce")
    if work["date"].isna().any():
        raise ValueError("Invalid calendar dates in raw dataset.")

    # Extract scheduled hour and minute-of-hour from HHMM integers
    for src_col, prefix in [("sched_dep_time", "sched"), ("sched_arr_time", "sched_arr")]:
        vals = pd.to_numeric(work[src_col], errors="raise").astype(int)
        hh, mm = vals // 100, vals % 100
        work[f"{prefix}_hour"] = hh
        work[f"{prefix}_minute"] = mm

    # Scheduled origin-hour count on ALL 336,776 rows BEFORE dropping unlabeled rows
    work["scheduled_origin_hour_count"] = work.groupby(
        ["date", "origin", "sched_hour"], dropna=False
    )["flight"].transform("size")

    # Drop flights without observed arrival delay (cancelled/diverted)
    data = work.loc[work["arr_delay"].notna()].copy()
    data["y"] = (data["arr_delay"] >= 15).astype("int8")
    data["weekday"] = data["date"].dt.dayofweek
    data["day_of_year"] = data["date"].dt.dayofyear

    # Cyclical features (matches Preprocessing.ipynb cell 11 exactly)
    data["hour_sin"] = np.sin(2 * np.pi * data["sched_hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["sched_hour"] / 24)
    data["arr_hour_sin"] = np.sin(2 * np.pi * data["sched_arr_hour"] / 24)
    data["arr_hour_cos"] = np.cos(2 * np.pi * data["sched_arr_hour"] / 24)
    data["weekday_sin"] = np.sin(2 * np.pi * data["weekday"] / 7)
    data["weekday_cos"] = np.cos(2 * np.pi * data["weekday"] / 7)
    data["year_day_sin"] = np.sin(2 * np.pi * (data["day_of_year"] - 1) / 365.25)
    data["year_day_cos"] = np.cos(2 * np.pi * (data["day_of_year"] - 1) / 365.25)

    for col in ["carrier", "origin", "dest"]:
        data[col] = data[col].astype("string").fillna("MISSING").astype(str)

    # Keep flight as int64 to match 02_Model_Application.ipynb (pd.read_csv behavior)
    data["flight"] = pd.to_numeric(data["flight"], errors="raise").astype(np.int64)

    # Destination grouping learned from training-month (1-8) full schedule counts >= 100
    train_schedule_dest_counts = (
        work.loc[work["date"].dt.month.between(1, 8), "dest"]
        .astype("string")
        .fillna("MISSING")
        .value_counts()
    )
    frequent_destinations = sorted(
        train_schedule_dest_counts[train_schedule_dest_counts >= 100].index.astype(str).tolist()
    )
    freq_set = set(frequent_destinations)
    dest_values = data["dest"].astype("string").fillna("MISSING")
    data["dest_grouped"] = dest_values.where(dest_values.isin(freq_set), "OTHER")

    # Chronological splits for 2013
    month = data["date"].dt.month
    data["split"] = np.select(
        [month.between(1, 8), month.between(9, 10), month.between(11, 12)],
        ["train", "validation", "test"],
        default="UNASSIGNED",
    )
    return work, data, frequent_destinations


def build_preprocessor() -> ColumnTransformer:
    """Reproduce Notebooks/02_Model_Application.ipynb cell 30 preprocessor."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def export_lookup_files(work: pd.DataFrame, data: pd.DataFrame, frequent_destinations: list, out_dir: Path):
    """Export small lookup tables to demo/app_data/ without shipping the 336k-row dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valid carriers with full names
    carrier_rows = (
        work[["carrier", "name"]]
        .drop_duplicates()
        .sort_values("carrier")
        .to_dict(orient="records")
    )
    with open(out_dir / "carriers.json", "w") as f:
        json.dump(carrier_rows, f, indent=2)

    # 2. Valid origins (JFK, LGA, EWR)
    origins = sorted(work["origin"].dropna().astype(str).unique().tolist())
    with open(out_dir / "origins.json", "w") as f:
        json.dump(origins, f, indent=2)

    # 3. All destinations with dest_grouped mapping
    all_dests = sorted(work["dest"].dropna().astype(str).unique().tolist())
    freq_set = set(frequent_destinations)
    dest_map = {d: (d if d in freq_set else "OTHER") for d in all_dests}
    with open(out_dir / "destinations.json", "w") as f:
        json.dump(
            {
                "frequent_destinations": frequent_destinations,
                "dest_to_grouped": dest_map,
            },
            f,
            indent=2,
        )

    # 4. Route distance per (origin, dest)
    dist_series = work.groupby(["origin", "dest"])["distance"].median()
    route_distances = {f"{orig}-{dest}": int(round(dist)) for (orig, dest), dist in dist_series.items()}
    with open(out_dir / "route_distances.json", "w") as f:
        json.dump(route_distances, f, indent=2)

    # 5. Exact scheduled_origin_hour_count per (date, origin, sched_hour) from all 336,776 rows
    counts_df = (
        work.groupby(["date", "origin", "sched_hour"], dropna=False)["flight"]
        .size()
        .reset_index(name="scheduled_origin_hour_count")
    )
    counts_df["date"] = counts_df["date"].dt.strftime("%Y-%m-%d")
    counts_df.to_csv(out_dir / "origin_hour_counts.csv.gz", index=False, compression="gzip")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    demo_dir = Path(__file__).resolve().parent
    app_data_dir = demo_dir / "app_data"

    raw = pd.read_csv(repo_root / "Datasets" / "flights.zip")
    work, data, frequent_destinations = build_feature_table(raw)

    train_df = data.loc[data["split"] == "train"].copy()
    val_df = data.loc[data["split"] == "validation"].copy()
    test_df = data.loc[data["split"] == "test"].copy()

    X_train, y_train = train_df[FEATURES].copy(), train_df["y"].astype(int).copy()
    X_val, y_val = val_df[FEATURES].copy(), val_df["y"].astype(int).copy()
    X_test, y_test = test_df[FEATURES].copy(), test_df["y"].astype(int).copy()

    # Exact selected model from Notebooks/02_Model_Application.ipynb cell 33
    lr_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    lr_pipeline.fit(X_train, y_train)

    # Validation check (also compute max-F1 threshold for transparency)
    val_prob = lr_pipeline.predict_proba(X_val)[:, 1]
    p_val, r_val, t_val = precision_recall_curve(y_val, val_prob)
    f1_val = 2 * p_val[:-1] * r_val[:-1] / (p_val[:-1] + r_val[:-1] + 1e-12)
    reproduced_val_threshold = float(t_val[np.argmax(f1_val)])

    # Test evaluation at frozen threshold 0.2611
    test_prob = lr_pipeline.predict_proba(X_test)[:, 1]
    test_pred_frozen = (test_prob >= FROZEN_THRESHOLD).astype(int)

    reproduced_metrics = {
        "selected_model": "Logistic Regression",
        "scikit_learn_version": sklearn.__version__,
        "n_features_encoded": int(lr_pipeline.named_steps["model"].n_features_in_),
        "validation_ap": float(average_precision_score(y_val, val_prob)),
        "validation_roc_auc": float(roc_auc_score(y_val, val_prob)),
        "reproduced_val_max_f1_threshold": reproduced_val_threshold,
        "frozen_threshold": FROZEN_THRESHOLD,
        "test_ap": float(average_precision_score(y_test, test_prob)),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_precision_at_0_2611": float(precision_score(y_test, test_pred_frozen, zero_division=0)),
        "test_recall_at_0_2611": float(recall_score(y_test, test_pred_frozen, zero_division=0)),
        "test_f1_at_0_2611": float(f1_score(y_test, test_pred_frozen, zero_division=0)),
        "test_accuracy_at_0_2611": float(accuracy_score(y_test, test_pred_frozen)),
        "base_rate_overall": float(data["y"].mean()),
        "base_rate_train": float(y_train.mean()),
        "base_rate_val": float(y_val.mean()),
        "base_rate_test": float(y_test.mean()),
        "original_notebook_metrics": {
            "validation_ap": 0.2348,
            "validation_roc_auc": 0.6446,
            "threshold": 0.2611,
            "test_ap": 0.3359,
            "test_roc_auc": 0.6070,
            "test_precision": 0.3415,
            "test_recall": 0.4456,
            "test_f1": 0.3867,
            "test_accuracy": 0.6349,
        },
    }

    joblib.dump(lr_pipeline, demo_dir / "model.joblib")
    export_lookup_files(work, data, frequent_destinations, app_data_dir)
    with open(app_data_dir / "model_meta.json", "w") as f:
        json.dump(reproduced_metrics, f, indent=2)

    total_bytes = sum(p.stat().st_size for p in app_data_dir.rglob("*") if p.is_file())
    print("Exported model.joblib and app_data/ successfully.")
    print(f"app_data/ total size: {total_bytes / 1024:.1f} KB ({total_bytes / (1024*1024):.3f} MB)")
    print("Reproduced metrics (reproduced locally; original notebook reports AP 0.3359, ROC-AUC 0.6070):")
    for k, v in reproduced_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif not isinstance(v, dict):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
