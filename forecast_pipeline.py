"""
Memory-conscious global monthly forecasting pipeline for AgriPrice.

Input:
  final_monthly_dataset_v1.parquet
Expected columns:
  State, District, Market, Commodity, Month, Monthly_Avg_Price, Observed_Days, Source

Outputs:
  forecast_backtest_metrics.csv
  forecast_backtest_predictions.parquet
  forecast_horizon_metrics.csv
  future_forecasts_3_12_months.csv
  forecast_series_eligibility.csv

Method:
  - Global direct-horizon CatBoost models for h=1..12 (one model per horizon).
  - Baselines: last-observation persistence and seasonal-naive (t-12 where available).
  - Time-based split by target month; no random split.
  - Series-specific forecasts are only emitted if the series has sufficient history
    and its last observation is recent relative to the latest month in the DATASET.
  - A separate dataset-age warning flags if the whole dataset is stale relative to today's date.
  - Forecast intervals are NOT generated; do not interpret point predictions as probabilities.
"""
from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

ID_COLS = ["State", "District", "Market", "Commodity"]
KEY_COLS = ["State", "District", "Market", "Commodity"]
DATE_COL = "Month"
TARGET_COL = "Monthly_Avg_Price"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/final_monthly_dataset_v1.parquet")
    p.add_argument("--output-dir", default="data")
    p.add_argument("--min-history", type=int, default=18,
                   help="Minimum number of observed months required for a forecast.")
    p.add_argument("--max-stale-months", type=int, default=3,
                   help="Forecast eligibility: series last observation must be within this many months of latest month in input dataset.")
    p.add_argument("--test-months", type=int, default=4,
                   help="Number of final dataset months reserved for test evaluation.")
    p.add_argument("--validation-months", type=int, default=3,
                   help="Number of months immediately before test used for validation reporting.")
    p.add_argument("--max-train-rows", type=int, default=350000,
                   help="Cap training examples per horizon to control memory. 0 means no cap.")
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--forecast-through", default="2027-12",
                   help="Target YYYY-MM month to extend recursive CatBoost rollout through (empty to disable).")
    return p.parse_args()

def norm_columns(df):
    aliases = {
        "State": ["state", "state_name"],
        "District": ["district", "district_name"],
        "Market": ["market", "market_center"],
        "Commodity": ["commodity"],
        "Month": ["month", "report_date", "Arrival_Date"],
        "Monthly_Avg_Price": ["monthly_avg_price", "modal_price", "Modal_Price", "price"],
        "Observed_Days": ["observed_days"],
        "Source": ["source"],
    }
    lower = {str(c).strip().lower(): c for c in df.columns}
    ren = {}
    for wanted, options in aliases.items():
        if wanted in df.columns:
            continue
        for opt in options:
            if opt.lower() in lower:
                ren[lower[opt.lower()]] = wanted
                break
    return df.rename(columns=ren)

def load_data(path):
    print(f"Loading {path} ...")
    df = pd.read_parquet(path) if str(path).lower().endswith((".parquet", ".pq")) else pd.read_csv(path, low_memory=False)
    df = norm_columns(df)
    missing = [c for c in KEY_COLS + [DATE_COL, TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; available columns: {list(df.columns)}")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce").dt.to_period("M").dt.to_timestamp()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    for c in KEY_COLS:
        df[c] = df[c].fillna("Unknown").astype("category")
    df = df.dropna(subset=[DATE_COL, TARGET_COL])
    df = df[df[TARGET_COL] > 0]
    # Consolidated dataset should have one row per key/month. If not, aggregate duplicates.
    df = df.groupby(KEY_COLS + [DATE_COL], observed=True, as_index=False).agg(
        Monthly_Avg_Price=(TARGET_COL, "median"),
        Observed_Days=("Observed_Days", "max") if "Observed_Days" in df.columns else (TARGET_COL, "size"),
        Source=("Source", "first") if "Source" in df.columns else (TARGET_COL, "size"),
    )
    df = df.sort_values(KEY_COLS + [DATE_COL]).reset_index(drop=True)
    df["Series_ID"] = df.groupby(KEY_COLS, observed=True, sort=False).ngroup().astype("int32")
    # Keep IDs and keys for output.
    return df

def add_calendar_features(df, target_month_col="Target_Month"):
    out = df.copy()
    month = out[target_month_col].dt.month.astype("int8")
    out["target_month_num"] = month
    out["target_month_sin"] = np.sin(2 * np.pi * month / 12.0).astype("float32")
    out["target_month_cos"] = np.cos(2 * np.pi * month / 12.0).astype("float32")
    out["target_year"] = out[target_month_col].dt.year.astype("int16")
    out["target_year_offset"] = (out["target_year"] - 2020).astype("int16")
    return out

def make_supervised(df, horizon):
    """
    Each row represents a forecast origin at month t and target y(t+h).
    Lag features are strictly backward-looking and require exact calendar month matches.
    """
    base_cols = ["Series_ID"] + KEY_COLS + [DATE_COL, TARGET_COL, "Observed_Days"]
    base = df[base_cols].copy()
    base = base.rename(columns={DATE_COL: "Origin_Month", TARGET_COL: "Origin_Price",
                                "Observed_Days": "Origin_Observed_Days"})
    base["Target_Month"] = base["Origin_Month"] + pd.offsets.MonthBegin(horizon)
    # Target lookup uses exact series and calendar month.
    targets = df[["Series_ID", DATE_COL, TARGET_COL]].rename(
        columns={DATE_COL: "Target_Month", TARGET_COL: "Target"}
    )
    data = base.merge(targets, on=["Series_ID", "Target_Month"], how="inner", sort=False)
    # Lag features joined by exact dates. Missing lags stay missing rather than using a prior arbitrary row.
    for lag in (1, 2, 3, 6, 12):
        lag_df = df[["Series_ID", DATE_COL, TARGET_COL]].copy()
        lag_df[DATE_COL] = lag_df[DATE_COL] + pd.offsets.MonthBegin(lag)
        lag_df = lag_df.rename(columns={DATE_COL: "Origin_Month", TARGET_COL: f"lag_{lag}"})
        data = data.merge(lag_df, on=["Series_ID", "Origin_Month"], how="left", sort=False)
        del lag_df
    data["change_1m"] = data["Origin_Price"] - data["lag_1"]
    data["change_3m"] = data["Origin_Price"] - data["lag_3"]
    data["ratio_lag12"] = data["Origin_Price"] / data["lag_12"].replace(0, np.nan)
    data = add_calendar_features(data)
    data["origin_month_num"] = data["Origin_Month"].dt.month.astype("int8")
    data["origin_year"] = data["Origin_Month"].dt.year.astype("int16")
    data["origin_month_sin"] = np.sin(2*np.pi*data["origin_month_num"]/12).astype("float32")
    data["origin_month_cos"] = np.cos(2*np.pi*data["origin_month_num"]/12).astype("float32")
    data["log_target"] = np.log(data["Target"].clip(lower=1e-6))
    return data

FEATURES = [
    "State", "District", "Market", "Commodity",
    "Origin_Price", "Origin_Observed_Days",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "change_1m", "change_3m", "ratio_lag12",
    "target_month_num", "target_month_sin", "target_month_cos",
    "target_year_offset", "origin_month_num", "origin_year",
    "origin_month_sin", "origin_month_cos",
]
CAT_FEATURES = ["State", "District", "Market", "Commodity"]

def metric_row(name, horizon, y, pred, split):
    y = np.asarray(y, dtype="float64")
    pred = np.asarray(pred, dtype="float64")
    err = pred - y
    return {"Model": name, "Horizon_Months": int(horizon), "Split": split,
            "Rows": int(len(y)), "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err**2))),
            "MSE": float(np.mean(err**2))}

def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.input)
    latest_data_month = df[DATE_COL].max()
    all_months = sorted(df[DATE_COL].drop_duplicates())
    if len(all_months) < args.test_months + args.validation_months + 2:
        raise ValueError("Not enough distinct months for requested train/validation/test split.")
    test_start = all_months[-args.test_months]
    validation_start = all_months[-(args.test_months + args.validation_months)]
    print(f"Rows={len(df):,}; series={df.Series_ID.nunique():,}; data range={df[DATE_COL].min():%Y-%m}..{latest_data_month:%Y-%m}")
    print(f"Validation target start={validation_start:%Y-%m}; test target start={test_start:%Y-%m}")
    if CatBoostRegressor is None:
        raise ImportError("catboost is required. Install with: pip install catboost")

    metric_rows, prediction_parts, trained_models = [], [], {}
    for h in range(1, 13):
        print(f"\nPreparing direct-horizon training data for h={h} ...")
        sup = make_supervised(df, h)
        # Target date determines split; origin rows after cutoff are never used for training.
        train = sup[sup["Target_Month"] < validation_start]
        valid = sup[(sup["Target_Month"] >= validation_start) & (sup["Target_Month"] < test_start)]
        test = sup[sup["Target_Month"] >= test_start]
        # Limit memory per horizon; sample reproducibly from train only.
        if args.max_train_rows and len(train) > args.max_train_rows:
            train = train.sample(n=args.max_train_rows, random_state=args.random_seed + h)
        print(f"train={len(train):,} valid={len(valid):,} test={len(test):,}")
        if len(train) < 100 or len(test) == 0:
            print("Skipping horizon due to insufficient training/test rows.")
            continue
        model = CatBoostRegressor(
            iterations=args.iterations, depth=8, learning_rate=0.04,
            loss_function="RMSE", eval_metric="RMSE",
            random_seed=args.random_seed + h, verbose=False,
            thread_count=2, allow_writing_files=False
        )
        model.fit(train[FEATURES], train["log_target"],
                  cat_features=CAT_FEATURES,
                  eval_set=(valid[FEATURES], valid["log_target"]) if len(valid) else None,
                  early_stopping_rounds=60 if len(valid) else None,
                  verbose=False)
        trained_models[h] = model
        for split_name, frame in [("validation", valid), ("test", test)]:
            if frame.empty: continue
            pred = np.exp(model.predict(frame[FEATURES]))
            # Baseline persistence: latest origin price copied to target.
            persistence = frame["Origin_Price"].to_numpy(dtype="float64")
            # Seasonal-naive uses exact t-12 if present, otherwise unavailable.
            seasonal = frame["lag_12"].to_numpy(dtype="float64")
            valid_seasonal = np.isfinite(seasonal) & (seasonal > 0)
            metric_rows.append(metric_row("Persistence baseline", h, frame["Target"], persistence, split_name))
            if valid_seasonal.any():
                metric_rows.append(metric_row("Seasonal naive (t-12)", h,
                                              frame.loc[valid_seasonal, "Target"], seasonal[valid_seasonal], split_name))
            metric_rows.append(metric_row("CatBoost log-target", h, frame["Target"], pred, split_name))
            if split_name == "test":
                part = frame[["Series_ID"] + KEY_COLS + ["Origin_Month", "Target_Month", "Target", "Origin_Price"]].copy()
                part["Horizon_Months"] = h
                part["Persistence_Prediction"] = persistence
                part["CatBoost_Prediction"] = pred
                part["Seasonal_Naive_Prediction"] = seasonal
                prediction_parts.append(part)
        del sup, train, valid, test

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(outdir / "forecast_horizon_metrics.csv", index=False)
    if prediction_parts:
        predictions = pd.concat(prediction_parts, ignore_index=True)
        predictions.to_parquet(outdir / "forecast_backtest_predictions.parquet", index=False)
    else:
        predictions = pd.DataFrame()
    # Concise per-horizon test comparison.
    if not metrics.empty:
        test_metrics = metrics[metrics.Split == "test"].copy()
        test_metrics.to_csv(outdir / "forecast_backtest_metrics.csv", index=False)
        print("\nTEST METRICS (lower is better):")
        print(test_metrics[["Horizon_Months", "Model", "Rows", "MAE", "RMSE"]].to_string(index=False))

    # Final refit: backtest metrics above remain based on the time-based holdout.
    # For deployment, refit each horizon on every historical supervised example whose
    # target month is known in the dataset. This avoids using a pre-validation model
    # to generate the final future forecasts.
    print("\nRefitting final deployment models on all available historical targets...")
    final_models = {}
    for h in range(1, 13):
        print(f"Preparing final training data for h={h} ...")
        sup_final = make_supervised(df, h)
        train_final = sup_final[sup_final["Target_Month"] <= latest_data_month].copy()
        if args.max_train_rows and len(train_final) > args.max_train_rows:
            train_final = train_final.sample(n=args.max_train_rows, random_state=args.random_seed + 1000 + h)
        if len(train_final) < 100:
            print(f"Skipping final model for h={h}: only {len(train_final)} training rows.")
            continue
        final_model = CatBoostRegressor(
            iterations=args.iterations, depth=8, learning_rate=0.04,
            loss_function="RMSE", eval_metric="RMSE",
            random_seed=args.random_seed + h, verbose=False,
            thread_count=2, allow_writing_files=False
        )
        final_model.fit(train_final[FEATURES], train_final["log_target"],
                        cat_features=CAT_FEATURES, verbose=False)
        final_models[h] = final_model
        del sup_final, train_final
    trained_models = final_models

    # Fit forecasts from each series' latest observation. Use final direct models for 1..12.
    print("\nBuilding future forecast rows...")
    series_meta = df.groupby("Series_ID", observed=True, sort=False).agg(
        last_month=(DATE_COL, "max"), months_available=(DATE_COL, "nunique")
    ).reset_index()
    latest_rows = df.sort_values(DATE_COL).groupby("Series_ID", observed=True, sort=False).tail(1)
    latest_rows = latest_rows.merge(series_meta, on="Series_ID", how="left")
    latest_rows["months_since_dataset_latest"] = (
        (latest_data_month.year - latest_rows["last_month"].dt.year) * 12
        + latest_data_month.month - latest_rows["last_month"].dt.month
    )
    # Eligibility is intentionally relative to latest month present in the dataset.
    eligible = latest_rows[
        (latest_rows["months_available"] >= args.min_history)
        & (latest_rows["months_since_dataset_latest"] <= args.max_stale_months)
    ].copy()
    eligibility = latest_rows[["Series_ID"] + KEY_COLS + ["last_month", "months_available", "months_since_dataset_latest"]].copy()
    eligibility["Eligible_For_Forecast"] = (
        (eligibility["months_available"] >= args.min_history)
        & (eligibility["months_since_dataset_latest"] <= args.max_stale_months)
    )
    eligibility["Reason"] = np.where(
        eligibility["months_available"] < args.min_history, "Insufficient history",
        np.where(eligibility["months_since_dataset_latest"] > args.max_stale_months,
                 "Stale relative to latest dataset month", "Eligible")
    )
    eligibility.to_csv(outdir / "forecast_series_eligibility.csv", index=False)

    # Warn if dataset itself is stale relative to today's date.
    today = pd.Timestamp.today().to_period("M").to_timestamp()
    dataset_age = (today.year-latest_data_month.year)*12 + today.month-latest_data_month.month
    print(f"Dataset latest month is {latest_data_month:%Y-%m}; age relative to current month: {dataset_age} months.")
    if dataset_age > 3:
        print("WARNING: The entire dataset is stale for current live forecasting. Forecasts below are model projections from the last available data, not current-market estimates.")

    future_rows = []
    if eligible.empty:
        print("No eligible series. Refresh the source data or relax eligibility criteria only with a documented reason.")
    else:
        forecast_through = (
            pd.Period(args.forecast_through, freq="M").to_timestamp()
            if str(args.forecast_through).strip()
            else None
        )
        # Build fast per-series lookup maps for observed history.
        history_map = {}
        days_map = {}
        eligible_sids = set(eligible["Series_ID"].astype(int).tolist())
        df_elig = df[df["Series_ID"].isin(eligible_sids)]
        for sid, grp in df_elig.groupby("Series_ID", observed=True, sort=False):
            sid_int = int(sid)
            dates = pd.to_datetime(grp[DATE_COL]).tolist()
            vals = grp[TARGET_COL].astype(float).tolist()
            days = grp["Observed_Days"].tolist()
            history_map[sid_int] = dict(zip(dates, vals))
            days_map[sid_int] = {d: (float(v) if pd.notna(v) else np.nan) for d, v in zip(dates, days)}

        # Base metadata per eligible series (remains fixed across recursive cycles).
        base_meta = []
        for row in eligible.itertuples(index=False):
            sid_int = int(row.Series_ID)
            base_meta.append({
                "Series_ID": sid_int,
                "State": str(getattr(row, "State")),
                "District": str(getattr(row, "District")),
                "Market": str(getattr(row, "Market")),
                "Commodity": str(getattr(row, "Commodity")),
                "Last_Observed_Month": pd.Timestamp(row.last_month),
                "Last_Observed_Price": float(row.Monthly_Avg_Price),
                "Months_Available": int(row.months_available),
                "Months_Since_Dataset_Latest": int(row.months_since_dataset_latest),
            })

        def build_and_predict_cycle(cycle_origins, cycle_idx):
            """Predict h=1..12 in batches from each series' current virtual origin."""
            if not cycle_origins:
                return []
            cycle_rows = []
            status_label = (
                "Model forecast; inspect backtest performance"
                if cycle_idx == 0
                else "Recursive CatBoost rollout (uses prior predicted prices)"
            )
            for h, model in sorted(trained_models.items()):
                feat_rows = []
                meta_rows = []
                for item in cycle_origins:
                    sid_int = item["Series_ID"]
                    origin_month = item["Virtual_Origin_Month"]
                    origin_price = item["Virtual_Origin_Price"]
                    target_month = origin_month + pd.offsets.MonthBegin(h)
                    if forecast_through is not None and cycle_idx > 0 and target_month > forecast_through:
                        continue
                    lookup = history_map[sid_int]
                    feat = {
                        "State": item["State"],
                        "District": item["District"],
                        "Market": item["Market"],
                        "Commodity": item["Commodity"],
                        "Origin_Price": origin_price,
                        "Origin_Observed_Days": days_map[sid_int].get(origin_month, np.nan),
                    }
                    for lag in (1, 2, 3, 6, 12):
                        lag_date = origin_month - pd.offsets.MonthBegin(lag)
                        feat[f"lag_{lag}"] = lookup.get(lag_date, np.nan)
                    feat["change_1m"] = origin_price - feat["lag_1"] if pd.notna(feat["lag_1"]) else np.nan
                    feat["change_3m"] = origin_price - feat["lag_3"] if pd.notna(feat["lag_3"]) else np.nan
                    feat["ratio_lag12"] = (
                        origin_price / feat["lag_12"]
                        if pd.notna(feat["lag_12"]) and feat["lag_12"] != 0
                        else np.nan
                    )
                    m = target_month.month
                    feat["target_month_num"] = m
                    feat["target_month_sin"] = np.sin(2 * np.pi * m / 12)
                    feat["target_month_cos"] = np.cos(2 * np.pi * m / 12)
                    feat["target_year_offset"] = target_month.year - 2020
                    feat["origin_month_num"] = origin_month.month
                    feat["origin_year"] = origin_month.year
                    feat["origin_month_sin"] = np.sin(2 * np.pi * origin_month.month / 12)
                    feat["origin_month_cos"] = np.cos(2 * np.pi * origin_month.month / 12)
                    feat_rows.append(feat)
                    meta_rows.append((item, target_month))

                if not feat_rows:
                    continue
                X = pd.DataFrame(feat_rows)[FEATURES]
                for c in CAT_FEATURES:
                    X[c] = X[c].astype(str)
                preds = np.exp(model.predict(X))
                for (item, target_month), pred in zip(meta_rows, preds):
                    pred_val = float(pred)
                    sid_int = item["Series_ID"]
                    history_map[sid_int][target_month] = pred_val
                    total_h = (
                        (target_month.year - item["Last_Observed_Month"].year) * 12
                        + (target_month.month - item["Last_Observed_Month"].month)
                    )
                    cycle_rows.append({
                        "State": item["State"],
                        "District": item["District"],
                        "Market": item["Market"],
                        "Commodity": item["Commodity"],
                        "Last_Observed_Month": item["Last_Observed_Month"],
                        "Last_Observed_Price": item["Last_Observed_Price"],
                        "Months_Available": item["Months_Available"],
                        "Months_Since_Dataset_Latest": item["Months_Since_Dataset_Latest"],
                        "Forecast_Horizon_Months": total_h,
                        "Forecast_Month": target_month,
                        "CatBoost_Forecast": pred_val,
                        "Persistence_Baseline": item["Last_Observed_Price"],
                        "Forecast_Status": status_label,
                        "Dataset_Latest_Month": latest_data_month,
                        "Dataset_Age_Months_Today": dataset_age,
                        "Dataset_Currentness_Warning": (
                            "STALE DATASET — refresh before using as current forecast"
                            if dataset_age > 3
                            else "Dataset age within 3 months"
                        ),
                    })
            return cycle_rows

        # Cycle 0: Direct horizons h=1..12 from actual Last_Observed_Month.
        current_origins = [
            {**m, "Virtual_Origin_Month": m["Last_Observed_Month"], "Virtual_Origin_Price": m["Last_Observed_Price"]}
            for m in base_meta
        ]
        future_rows.extend(build_and_predict_cycle(current_origins, cycle_idx=0))

        # Recursive rollout cycles: advance virtual origin by 12 months until forecast_through is reached.
        if forecast_through is not None and trained_models:
            max_direct_h = max(trained_models.keys())
            cycle_idx = 1
            while True:
                next_origins = []
                for m in base_meta:
                    next_origin = m["Last_Observed_Month"] + pd.offsets.MonthBegin(cycle_idx * max_direct_h)
                    if next_origin >= forecast_through:
                        continue
                    origin_pred = history_map[m["Series_ID"]].get(next_origin)
                    if origin_pred is None or not np.isfinite(origin_pred):
                        continue
                    next_origins.append({
                        **m,
                        "Virtual_Origin_Month": next_origin,
                        "Virtual_Origin_Price": float(origin_pred),
                    })
                if not next_origins:
                    break
                print(f"Running recursive CatBoost rollout cycle {cycle_idx} for {len(next_origins):,} series...")
                future_rows.extend(build_and_predict_cycle(next_origins, cycle_idx=cycle_idx))
                cycle_idx += 1
    forecasts = pd.DataFrame(future_rows)
    forecasts.to_parquet(outdir / "future_forecasts_3_12_months.parquet", index=False)
    forecasts.to_csv(outdir / "future_forecasts_3_12_months.csv", index=False)
    print(f"\nOutputs saved under: {outdir.resolve()}")
    print(f"Eligible series: {len(eligible):,} / {len(latest_rows):,}")
    print("Review test metrics first. Do not deploy a CatBoost horizon if it does not beat persistence/seasonal naive on the same test rows.")

if __name__ == "__main__":
    main()
