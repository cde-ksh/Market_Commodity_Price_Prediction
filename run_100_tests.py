import pandas as pd
import numpy as np
from pathlib import Path

ORIG_DIR = Path("/Users/kshiraj/Desktop/agri_price_dashboard_v4/data")
NEW_DIR = Path("/Users/kshiraj/Desktop/agri_price_2/data")

print("Loading datasets...")
hist = pd.read_parquet(NEW_DIR / "final_monthly_dataset_v1.parquet")
hist["Month"] = pd.to_datetime(hist["Month"]).dt.to_period("M").dt.to_timestamp()

fc_orig = pd.read_csv(ORIG_DIR / "future_forecasts_3_12_months.csv", low_memory=False)
fc_new_pq = NEW_DIR / "future_forecasts_3_12_months.parquet"
fc_new = pd.read_parquet(fc_new_pq) if fc_new_pq.exists() else pd.read_csv(NEW_DIR / "future_forecasts_3_12_months.csv", low_memory=False)
bt_new = pd.read_parquet(NEW_DIR / "forecast_backtest_predictions.parquet")

KEY = ["State", "District", "Market", "Commodity"]

# Sample 100 deterministic eligible series across states & commodities
all_series = fc_new[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
sample_100 = all_series.sample(n=100, random_state=42).reset_index(drop=True)

print(f"\n=== RUNNING 100 TEST CASES (Sampled Series: {len(sample_100)}) ===")
print(f"Unique States in 100 cases: {sample_100['State'].nunique()}, Unique Commodities: {sample_100['Commodity'].nunique()}")

# Merge sample_100 with forecasts & historicals
fc_new_100 = fc_new.merge(sample_100, on=KEY, how="inner")
fc_orig_100 = fc_orig.merge(sample_100, on=KEY, how="inner")
hist_100 = hist.merge(sample_100, on=KEY, how="inner")

# 1. Test Case Check: Last_Observed_Month & Last_Observed_Price match original historical data
hist_latest = hist_100.sort_values("Month").groupby(KEY, as_index=False).tail(1)[KEY + ["Month", "Monthly_Avg_Price"]]
new_latest = fc_new_100[KEY + ["Last_Observed_Month", "Last_Observed_Price"]].drop_duplicates()
new_latest["Last_Observed_Month"] = pd.to_datetime(new_latest["Last_Observed_Month"])
chk1 = new_latest.merge(hist_latest, on=KEY, how="inner")
exact_month = (chk1["Last_Observed_Month"] == chk1["Month"]).sum()
exact_price = np.isclose(chk1["Last_Observed_Price"], chk1["Monthly_Avg_Price"], rtol=1e-5).sum()

# 2. Test Case Check: Direct Horizon (h=1..12) comparison between agri_price_2 and original agri_price_dashboard_v4
direct_new = fc_new_100[fc_new_100["Forecast_Horizon_Months"] <= 12][KEY + ["Forecast_Horizon_Months", "CatBoost_Forecast"]]
direct_orig = fc_orig_100[fc_orig_100["Forecast_Horizon_Months"] <= 12][KEY + ["Forecast_Horizon_Months", "CatBoost_Forecast"]]
comp_direct = direct_new.merge(direct_orig, on=KEY + ["Forecast_Horizon_Months"], suffixes=("_new", "_orig"))
comp_direct["abs_diff"] = (comp_direct["CatBoost_Forecast_new"] - comp_direct["CatBoost_Forecast_orig"]).abs()
comp_direct["pct_diff"] = comp_direct["abs_diff"] / comp_direct["CatBoost_Forecast_orig"].replace(0, np.nan) * 100

# 3. Test Case Check: 2027 Recursive Rollout validity & comparison vs historical min/median/max
fc_2027 = fc_new_100[fc_new_100["Forecast_Month"].str.startswith("2027")].copy()
hist_stats = hist_100.groupby(KEY, as_index=False).agg(
    Hist_Min=("Monthly_Avg_Price", "min"),
    Hist_Median=("Monthly_Avg_Price", "median"),
    Hist_Max=("Monthly_Avg_Price", "max"),
)
chk_2027 = fc_2027.groupby(KEY, as_index=False).agg(
    Months_2027=("Forecast_Month", "nunique"),
    Pred_Min_2027=("CatBoost_Forecast", "min"),
    Pred_Mean_2027=("CatBoost_Forecast", "mean"),
    Pred_Max_2027=("CatBoost_Forecast", "max"),
    Last_Price=("Last_Observed_Price", "first"),
).merge(hist_stats, on=KEY, how="inner")

has_12_months_2027 = (chk_2027["Months_2027"] == 12).sum()
positive_valid_2027 = ((chk_2027["Pred_Min_2027"] > 0) & chk_2027["Pred_Mean_2027"].notna()).sum()
within_hist_band = (
    (chk_2027["Pred_Mean_2027"] >= chk_2027["Hist_Min"] * 0.5) &
    (chk_2027["Pred_Mean_2027"] <= chk_2027["Hist_Max"] * 1.5)
).sum()
ratio_2027_vs_last = chk_2027["Pred_Mean_2027"] / chk_2027["Last_Price"]

# 4. Test Case Check: Held-out Backtest vs ACTUAL original historical data (100 sampled series)
bt_100 = bt_new.merge(sample_100, on=KEY, how="inner")
bt_100["cb_err"] = (bt_100["CatBoost_Prediction"] - bt_100["Target"]).abs()
bt_100["pers_err"] = (bt_100["Persistence_Prediction"] - bt_100["Target"]).abs()
bt_100["cb_ape"] = bt_100["cb_err"] / bt_100["Target"] * 100
bt_100["pers_ape"] = bt_100["pers_err"] / bt_100["Target"] * 100

bt_series_summary = bt_100.groupby(KEY, as_index=False).agg(
    CB_MAE=("cb_err", "mean"),
    Pers_MAE=("pers_err", "mean"),
    CB_MAPE=("cb_ape", "mean"),
    Pers_MAPE=("pers_ape", "mean"),
)
cb_beats_pers_count = (bt_series_summary["CB_MAE"] < bt_series_summary["Pers_MAE"]).sum()

print("\n--- TEST SUITE RESULTS (100 CASES) ---")
print(f"1. Historical Anchor Match (Last_Observed_Month == Original): {exact_month}/100")
print(f"2. Historical Anchor Match (Last_Observed_Price == Original): {exact_price}/100")
print(f"3. Direct Forecast Match vs Original (h=1..12, n={len(comp_direct)} rows): mean pct diff = {comp_direct['pct_diff'].mean():.4f}%, max abs diff = Rs.{comp_direct['abs_diff'].max():.4f}")
print(f"4. 2027 Coverage (All 12 months Jan-Dec 2027 present): {has_12_months_2027}/100")
print(f"5. 2027 Validity (Positive, non-NaN predictions): {positive_valid_2027}/100")
print(f"6. 2027 Realism (Mean within 0.5x Hist_Min to 1.5x Hist_Max): {within_hist_band}/100")
print(f"7. 2027 Mean/Last_Price Ratio: median={ratio_2027_vs_last.median():.3f}, p5={ratio_2027_vs_last.quantile(0.05):.3f}, p95={ratio_2027_vs_last.quantile(0.95):.3f}")
print(f"8. Held-Out Backtest vs Actual Original Data ({len(bt_series_summary)} series with test rows):")
print(f"   - CatBoost MAE (mean across series): Rs.{bt_series_summary['CB_MAE'].mean():.2f} vs Persistence MAE: Rs.{bt_series_summary['Pers_MAE'].mean():.2f}")
print(f"   - CatBoost MAPE (median): {bt_series_summary['CB_MAPE'].median():.2f}% vs Persistence MAPE: {bt_series_summary['Pers_MAPE'].median():.2f}%")
print(f"   - CatBoost beats Persistence on MAE: {cb_beats_pers_count}/{len(bt_series_summary)} series ({cb_beats_pers_count/len(bt_series_summary)*100:.1f}%)")

print("\n--- SAMPLE 5 TEST CASES (Actual Hist vs 2027 Forecast) ---")
sample_view = chk_2027[["State", "Market", "Commodity", "Last_Price", "Hist_Median", "Pred_Mean_2027"]].head(5)
print(sample_view.round(1).to_string(index=False))
