"""
Streamlit live demo for the Phase 1 NYC 2013 Flight Delay Prediction model
(selected Logistic Regression pipeline from Notebooks/02_Model_Application.ipynb).
"""

import datetime
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DEMO_DIR = Path(__file__).resolve().parent
APP_DATA_DIR = DEMO_DIR / "app_data"
MODEL_PATH = DEMO_DIR / "model.joblib"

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


@st.cache_resource
def load_model():
    """Load the serialized scikit-learn Pipeline once per process."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_lookups() -> Dict:
    """Load precomputed 2013 schedule lookups and model metadata from demo/app_data/."""
    with open(APP_DATA_DIR / "carriers.json") as f:
        carriers = json.load(f)
    with open(APP_DATA_DIR / "origins.json") as f:
        origins = json.load(f)
    with open(APP_DATA_DIR / "destinations.json") as f:
        destinations = json.load(f)
    with open(APP_DATA_DIR / "route_distances.json") as f:
        route_distances = json.load(f)
    with open(APP_DATA_DIR / "model_meta.json") as f:
        model_meta = json.load(f)

    counts_df = pd.read_csv(APP_DATA_DIR / "origin_hour_counts.csv.gz")
    origin_hour_counts = {
        (row.date, row.origin, int(row.sched_hour)): int(row.scheduled_origin_hour_count)
        for row in counts_df.itertuples(index=False)
    }

    return {
        "carriers": carriers,
        "carrier_map": {c["carrier"]: c["name"] for c in carriers},
        "origins": origins,
        "dest_to_grouped": destinations["dest_to_grouped"],
        "frequent_destinations": set(destinations["frequent_destinations"]),
        "route_distances": route_distances,
        "origin_hour_counts": origin_hour_counts,
        "model_meta": model_meta,
    }


def parse_hhmm(raw_time: str) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """Parse 'HH:MM' or 'HHMM' into (hour, minute), returning an error message if invalid."""
    text = raw_time.strip()
    if not text:
        return None, None, "Time cannot be empty. Use HH:MM (e.g., 14:30) or HHMM (e.g., 1430)."

    if ":" in text:
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
        if not m:
            return None, None, f"Invalid time format '{text}'. Use 24-hour HH:MM (00:00 to 23:59)."
        hh, mm = int(m.group(1)), int(m.group(2))
    else:
        if not text.isdigit() or len(text) > 4:
            return None, None, f"Invalid time '{text}'. Use 24-hour HH:MM or HHMM (0000 to 2359)."
        val = int(text)
        hh, mm = val // 100, val % 100

    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None, None, f"Impossible time '{text}'. Hour must be 00–23 and minute must be 00–59."
    return hh, mm, None


def validate_and_build_features(
    carrier: str,
    origin: str,
    dest: str,
    flight_raw: str,
    flight_date: datetime.date,
    dep_time_raw: str,
    arr_time_raw: str,
    lookups: Dict,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict], Optional[str]]:
    """
    Validate all inputs and build the exact 16-column DataFrame expected by the
    trained Logistic Regression pipeline (matching Preprocessing.ipynb cell 11).
    """
    if carrier not in lookups["carrier_map"]:
        return None, None, f"Unknown carrier '{carrier}'. Select a valid 2013 NYC carrier."

    if origin not in lookups["origins"]:
        return None, None, f"Invalid origin '{origin}'. Must be one of {', '.join(lookups['origins'])}."

    if dest not in lookups["dest_to_grouped"]:
        return None, None, f"Unknown destination '{dest}'. Select a valid airport code from the 2013 dataset."

    if not isinstance(flight_date, datetime.date) or flight_date.year != 2013:
        return None, None, "Date must be within calendar year 2013 (2013-01-01 to 2013-12-31)."

    flight_text = str(flight_raw).strip()
    if not flight_text.isdigit():
        return None, None, f"Invalid flight number '{flight_raw}'. Enter a positive integer (e.g., 1545)."
    flight_num = int(flight_text)
    if not (1 <= flight_num <= 9999):
        return None, None, f"Flight number '{flight_num}' is out of range (expected 1–9999)."

    dep_hh, dep_mm, dep_err = parse_hhmm(dep_time_raw)
    if dep_err:
        return None, None, f"Scheduled departure time error — {dep_err}"

    arr_hh, arr_mm, arr_err = parse_hhmm(arr_time_raw)
    if arr_err:
        return None, None, f"Scheduled arrival time error — {arr_err}"

    route_key = f"{origin}-{dest}"
    if route_key not in lookups["route_distances"]:
        return (
            None,
            None,
            f"No flights operated route {origin} → {dest} in the 2013 NYC dataset, so route distance cannot be looked up.",
        )

    distance = lookups["route_distances"][route_key]
    dest_grouped = lookups["dest_to_grouped"][dest]

    date_str = flight_date.strftime("%Y-%m-%d")
    count_key = (date_str, origin, dep_hh)
    hour_count_exact = count_key in lookups["origin_hour_counts"]
    scheduled_origin_hour_count = lookups["origin_hour_counts"].get(count_key, 0)

    # Exact feature equations from Notebooks/Preprocessing.ipynb cell 11
    weekday = flight_date.weekday()  # 0 = Monday .. 6 = Sunday
    day_of_year = flight_date.timetuple().tm_yday

    row = {
        "carrier": str(carrier),
        "origin": str(origin),
        "dest_grouped": str(dest_grouped),
        "flight": np.int64(flight_num),
        "distance": float(distance),
        "sched_minute": int(dep_mm),
        "sched_arr_minute": int(arr_mm),
        "scheduled_origin_hour_count": int(scheduled_origin_hour_count),
        "hour_sin": float(np.sin(2 * np.pi * dep_hh / 24)),
        "hour_cos": float(np.cos(2 * np.pi * dep_hh / 24)),
        "arr_hour_sin": float(np.sin(2 * np.pi * arr_hh / 24)),
        "arr_hour_cos": float(np.cos(2 * np.pi * arr_hh / 24)),
        "weekday_sin": float(np.sin(2 * np.pi * weekday / 7)),
        "weekday_cos": float(np.cos(2 * np.pi * weekday / 7)),
        "year_day_sin": float(np.sin(2 * np.pi * (day_of_year - 1) / 365.25)),
        "year_day_cos": float(np.cos(2 * np.pi * (day_of_year - 1) / 365.25)),
    }

    feature_df = pd.DataFrame([row], columns=FEATURES)
    feature_df["flight"] = feature_df["flight"].astype(np.int64)

    details = {
        "date_str": date_str,
        "dep_str": f"{dep_hh:02d}:{dep_mm:02d}",
        "arr_str": f"{arr_hh:02d}:{arr_mm:02d}",
        "distance": distance,
        "dest_grouped": dest_grouped,
        "scheduled_origin_hour_count": scheduled_origin_hour_count,
        "hour_count_exact": hour_count_exact,
        "flight_num": flight_num,
    }
    return feature_df, details, None


def predict_flight_delay(
    model,
    carrier: str,
    origin: str,
    dest: str,
    flight_raw: str,
    flight_date: datetime.date,
    dep_time_raw: str,
    arr_time_raw: str,
    lookups: Dict,
) -> Tuple[Optional[Dict], Optional[str]]:
    """Validate inputs, construct feature row, and return probability + verdict."""
    feature_df, details, err = validate_and_build_features(
        carrier=carrier,
        origin=origin,
        dest=dest,
        flight_raw=flight_raw,
        flight_date=flight_date,
        dep_time_raw=dep_time_raw,
        arr_time_raw=arr_time_raw,
        lookups=lookups,
    )
    if err:
        return None, err

    prob = float(model.predict_proba(feature_df)[0, 1])
    threshold = float(lookups["model_meta"]["frozen_threshold"])
    verdict = "Higher delay risk" if prob >= threshold else "Lower delay risk"

    return {
        "probability": prob,
        "threshold": threshold,
        "verdict": verdict,
        "details": details,
        "feature_df": feature_df,
    }, None


def main():
    st.set_page_config(
        page_title="NYC 2013 Flight Delay Risk Demo",
        page_icon="✈️",
        layout="centered",
    )

    st.title("NYC 2013 Flight Delay Predictor")
    st.caption(
        "Live demo of the Phase 1 Logistic Regression pipeline selected in "
        "`Notebooks/02_Model_Application.ipynb` (prediction cutoff: **6:00 PM the day before departure**)."
    )

    model = load_model()
    lookups = load_lookups()
    meta = lookups["model_meta"]

    carrier_options = [c["carrier"] for c in lookups["carriers"]]
    dest_options = sorted(lookups["dest_to_grouped"].keys())

    with st.form("flight_input_form"):
        col1, col2 = st.columns(2)
        with col1:
            carrier = st.selectbox(
                "Carrier",
                options=carrier_options,
                index=carrier_options.index("B6") if "B6" in carrier_options else 0,
                format_func=lambda code: f"{code} — {lookups['carrier_map'].get(code, code)}",
            )
            origin = st.selectbox(
                "Origin airport",
                options=lookups["origins"],
                index=lookups["origins"].index("JFK") if "JFK" in lookups["origins"] else 0,
            )
            dest = st.selectbox(
                "Destination airport",
                options=dest_options,
                index=dest_options.index("SFO") if "SFO" in dest_options else 0,
                format_func=lambda d: (
                    f"{d} (grouped as OTHER)" if lookups["dest_to_grouped"][d] == "OTHER" else d
                ),
            )
            flight_raw = st.text_input("Flight number", value="303", help="Integer flight number (1–9999).")

        with col2:
            flight_date = st.date_input(
                "Scheduled departure date (2013 only)",
                value=datetime.date(2013, 11, 15),
                min_value=datetime.date(2013, 1, 1),
                max_value=datetime.date(2013, 12, 31),
            )
            dep_time_raw = st.text_input(
                "Scheduled departure time (24h HH:MM or HHMM)",
                value="18:30",
            )
            arr_time_raw = st.text_input(
                "Scheduled arrival time (24h HH:MM or HHMM)",
                value="21:55",
            )

        st.form_submit_button("Predict delay risk", type="primary")

    result, err = predict_flight_delay(
        model=model,
        carrier=carrier,
        origin=origin,
        dest=dest,
        flight_raw=flight_raw,
        flight_date=flight_date,
        dep_time_raw=dep_time_raw,
        arr_time_raw=arr_time_raw,
        lookups=lookups,
    )

    if err:
        st.error(err)
    else:
        details = result["details"]
        prob = result["probability"]
        thresh = result["threshold"]
        base_rate = meta["base_rate_overall"]

        # Looked-up route and schedule context
        st.subheader("Schedule Lookups")
        m1, m2, m3 = st.columns(3)
        m1.metric("Route distance", f"{details['distance']:,} mi")
        m2.metric("Origin-hour scheduled flights", f"{details['scheduled_origin_hour_count']}")
        m3.metric("Model `dest_grouped`", details["dest_grouped"])

        if not details["hour_count_exact"]:
            st.caption(
                f"Note: 0 flights were scheduled at {origin} during hour "
                f"{details['dep_str'][:2]}:xx on {details['date_str']} in the 2013 dataset."
            )

        # Prediction outputs
        st.subheader("Prediction")
        p1, p2 = st.columns(2)
        p1.metric("Predicted delay probability (>= 15 min)", f"{prob:.2%}")
        p2.metric("Decision threshold (validation max-F1)", f"{thresh:.4f}")

        if result["verdict"] == "Higher delay risk":
            st.warning(f"**Verdict: {result['verdict']}** (probability {prob:.2%} >= threshold {thresh:.2%})")
        else:
            st.success(f"**Verdict: {result['verdict']}** (probability {prob:.2%} < threshold {thresh:.2%})")

        diff_pp = (prob - base_rate) * 100
        direction = "above" if diff_pp >= 0 else "below"
        st.info(
            f"**Base-rate comparison:** This predicted probability ({prob:.2%}) is "
            f"**{abs(diff_pp):.1f} percentage points {direction}** the 2013 NYC dataset base delay rate "
            f"of **{base_rate:.2%}** (~25%; Nov–Dec test base rate: {meta['base_rate_test']:.2%})."
        )

    # Leakage controls note
    st.info(
        "**Leakage controls:** Post-departure fields (`dep_time`, `dep_delay`, `arr_time`, `air_time`) "
        "and unreliable/target fields (`arr_delay`, `tailnum`, `id`, `name`) are excluded because they are "
        "unknown at the **6:00 PM day-before prediction cutoff**."
    )

    # Model card expander
    with st.expander("Model card"):
        st.markdown(
            f"""
- **Model type:** `LogisticRegression(max_iter=1000, random_state=42)` inside a scikit-learn `Pipeline`
  (`SimpleImputer(median)` + `StandardScaler` on 12 numeric features; `SimpleImputer(most_frequent)` +
  `OneHotEncoder(handle_unknown="ignore", min_frequency=20)` on 4 categorical features → **{meta['n_features_encoded']:,} encoded inputs**).
- **Training / Validation / Test periods (2013):**
  - Train: Jan–Aug 2013 (`217,727` labelled flights, delay rate `{meta['base_rate_train']:.2%}`)
  - Validation: Sep–Oct 2013 (`55,628` labelled flights, delay rate `{meta['base_rate_val']:.2%}`)
  - Test: Nov–Dec 2013 (`53,991` labelled flights, delay rate `{meta['base_rate_test']:.2%}`)
- **Test metrics (Nov–Dec 2013, frozen threshold `0.2611`):**
  *reproduced locally (`scikit-learn {meta['scikit_learn_version']}`); original notebook reports AP 0.3359, ROC-AUC 0.6070*
  - **Average Precision (PR-AUC):** `{meta['test_ap']:.4f}`
  - **ROC-AUC:** `{meta['test_roc_auc']:.4f}`
  - **Precision @ 0.2611:** `{meta['test_precision_at_0_2611']:.4f}`
  - **Recall @ 0.2611:** `{meta['test_recall_at_0_2611']:.4f}`
  - **F1-score @ 0.2611:** `{meta['test_f1_at_0_2611']:.4f}`
- **Known limitations:**
  - **No weather observations:** Storm disruptions are invisible at the 6 PM day-before cutoff.
  - **Narrow scope:** Covers one calendar year (2013) and three New York origin airports (`JFK`, `LGA`, `EWR`).
  - **Modest ranking signal:** Test ROC-AUC is ~`0.61`, so schedule-only features provide limited separation.
  - **Excluded outcomes:** `9,430` cancelled and diverted flights (missing `arr_delay`) are omitted from training/testing.
  - **Schedule proxy:** `scheduled_origin_hour_count` counts scheduled departures in that origin-hour rather than actual runway or ATC congestion.
"""
        )


if __name__ == "__main__":
    main()
