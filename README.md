# Market_Commodity_Price_Prediction
End-to-end Indian agricultural mandi price analytics &amp; ML forecasting platform built on 1.45M+ monthly records (366 commodities). Features leakage-free lag engineering, 12 direct-horizon log-target CatBoost models, recursive 2027 rollout, temporal backtesting, a 7-tab Streamlit + Plotly dashboard, and a 100-case verification suite.
=======
# AgriPrice Market Intelligence (`agri_price_2`)

An end-to-end agricultural commodity price analytics and multi-horizon forecasting platform covering Indian mandi markets (`₹/quintal`). This project combines large-scale historical data engineering (`agricultureml.ipynb`), a direct-horizon **CatBoost** forecasting engine with **recursive 2027 rollout** (`forecast_pipeline.py`), a **7-tab interactive Streamlit dashboard** (`app.py`), and a **100-case verification suite** (`run_100_tests.py`).

> **Note:** `agri_price_2` is an enhanced branch of `agri_price_dashboard_v4` that preserves the original project untouched while adding batched inference, recursive CatBoost rollout through **December 2027**, and automated 100-case testing.

---

## End-to-End System Flow Diagram

```mermaid
flowchart TD
    subgraph S1["1. Raw Data & Exploration (agricultureml.ipynb)"]
        A1["Kaggle Daily Mandi Prices\n(2001–2025 CSVs, ~9.96M rows)"] --> B1["Commodity Name & Code\nStandardization + Deduplication"]
        A2["India Weather & Rainfall Data\n(Temp, Wind, Pressure, Rainfall)"] --> B2["District Polygon Mapping &\nSpatial Weather Merge"]
        B1 --> C1["Daily Feature Engineering\n(lag_1, lag_7, lag_30, rolling_7/30)"]
        B2 --> C1
    end

    subgraph S2["2. Auditing, Leakage Prevention & Monthly Pivot"]
        C1 --> D1["Baseline Experiments\n(XGBoost & CatBoost 300 iters)"]
        D1 --> D2["Outlier & Semantic Error Audit\n(Max error ₹1.91M -> Exclusion Policy)"]
        D2 --> D3["Leakage-Free Chronological Splits\n& Monthly Aggregation"]
        D3 --> E1[("data/final_monthly_dataset_v1.parquet\n1,454,766 rows | 89,814 series\n2021-01 to 2025-10")]
    end

    subgraph S3["3. Direct-Horizon CatBoost & Recursive 2027 Rollout (forecast_pipeline.py)"]
        E1 --> F1["Exact Calendar Lag Builder\n(lag_1, 2, 3, 6, 12 + cyclic month)"]
        F1 --> F2["Time-Based Backtest Split\n(Validation: 3m | Test: 4m)"]
        F2 --> F3["Train 12 Direct Log-Target Models\n(h = 1..12) vs Persistence & Seasonal-Naive"]
        F3 --> F4["Full-History Refit (h = 1..12)\non all historical targets"]
        F4 --> F5["Eligibility Filter\n(>=18m history, <=3m stale -> 18,916 series)"]
        F5 --> F6["Cycle 0: Direct Predictions\n(2025-08 to 2026-10 | 226,992 rows)"]
        F6 --> F7["Cycle 1 & 2: Recursive Rollout\n(Feed prior predictions -> 2027-12 | +268,485 rows)"]
        F7 --> G1[("data/future_forecasts_3_12_months.csv\n495,477 rows | 2025–2027")]
        F3 --> G2[("data/forecast_horizon_metrics.csv\ndata/forecast_backtest_metrics.csv\ndata/forecast_backtest_predictions.parquet")]
    end

    subgraph S4["4. Interactive Dashboard & Verification"]
        E1 --> H1["Streamlit Dashboard (app.py)"]
        G1 --> H1
        G2 --> H1
        H1 --> I1["7 Interactive Tabs:\nOverview | Explorer | Compare | Rankings\nForecasts (2025–2027) | Evaluation | Quality"]
        G1 --> J1["100-Case Test Suite (run_100_tests.py)\nAnchor, Realism & Backtest Verification"]
    end
```

---

## The Journey, Decisions & Hard Work (`agricultureml.ipynb`)

The attached notebook ([agricultureml.ipynb](../) — **439 cells**) documents the full research, trial-and-error, and engineering rigor behind this system before it was productionized into `forecast_pipeline.py` and `app.py`:

### 1. Multi-Dataset Ingestion & Standardization
* **Scale**: Loaded multi-year daily mandi arrival CSVs (`2001.csv`–`2024.csv`+) alongside `india_weather_rainfall_data.csv` (temperature, wind speed, air pressure, elevation, lat/long, rainfall) in memory-managed chunks (`gc.collect()`).
* **Entity Resolution**: Discovered `Commodity` vs. `Commodity_Code` many-to-many mismatches in raw Agmarknet records, standardized names (`strip().lower()`), audited duplicates, and used district polygons to spatially align weather stations with mandi districts (`~9.96M` merged daily rows).

### 2. Early Daily Models & The Turning Point
* **Daily Lag & Rolling Features**: Engineered `lag_1`, `lag_7`, `lag_30`, `rolling_mean_7`, `rolling_mean_30`, `rolling_std_7`, and `rolling_std_30`.
* **Model Trials**:
  * Tested **XGBoost** (`XGBRegressor` with `OneHotEncoder` + `SimpleImputer` via `sklearn.pipeline.Pipeline`).
  * Tested **CatBoostRegressor** (300 iterations on daily features: `MAE: 553.93`, `RMSE: 4,098.46`, `R²: 0.678`).
* **Critical Error Audit**: Inspecting the largest prediction errors (`price_prediction_results.csv`, `2.72M` evaluation rows) uncovered extreme outliers (up to `₹1,914,337` error) caused by skewed target values, unit/entry anomalies, and **semantic errors** in raw daily reporting.

### 3. Five Key Engineering Decisions
1. **Formal Exclusion Policy & Audit**: Built a cleaned base dataframe with explicit exclusion rules to filter corrupt/placeholder labels (e.g., `"Unknown"`, `"a lot"`, zero/negative prices) and anomalous entries before modeling.
2. **Strict Chronological Splits & No Target Leakage**: Replaced any random splitting with strict time-based train/validation/test splits and rebuilt lag/rolling features using **exact calendar offsets** (`pd.offsets.MonthBegin`) so missing months remain `NaN` rather than silently pulling stale prices from earlier rows.
3. **Daily → Monthly Pivot (`final_monthly_dataset_v1.parquet`)**: Daily mandi arrivals are sparse and noisy for many markets. Aggregating to monthly medians (`1,454,766` rows across `89,814` `(State, District, Market, Commodity)` series, `2021-01` to `2025-10`) dramatically improved signal-to-noise ratio and kept memory under control.
4. **Log-Target Transformation (`log_target`)**: High-value spices/cash crops dominated raw-rupee RMSE loss. Training CatBoost on `np.log(Monthly_Avg_Price)` and inverting with `np.exp()` stabilized learning across commodities ranging from `₹500/qtl` to `₹75,000+/qtl`.
5. **Direct Multi-Horizon Models + Honest Baselines**: Trained 12 separate direct models (`h = 1..12`) rather than relying on a single 1-step model, and benchmarked every horizon against **Persistence (last price)** and **Seasonal-Naive (`t-12`)** baselines.

### 4. Dashboard Architecture Fix (`v4` → `agri_price_2`)
* **Independent Cascading Forecast Filters**: Fixed a silent UI bug from earlier dashboard versions where global sidebar filters could blank out or misfilter the forecast view. Tab 5 uses independent cascading selectors (`Forecast Year → Forecast Month → State → District → Market → Commodity`).
* **Recursive 2027 CatBoost Rollout (`agri_price_2`)**: Because bundled historical observations end in **October 2025**, direct `h=1..12` models stop at **October 2026**. `agri_price_2` adds batched inference and recursive rollout (`--forecast-through 2027-12`) so CatBoost rolls forward through **December 2027** while clearly tagging rolled-out rows in `Forecast_Status`.

---

## Project Structure & Components

```text
agri_price_2/
├── app.py                              # 7-tab Streamlit analytical & forecasting dashboard
├── forecast_pipeline.py                # Direct-horizon CatBoost + recursive 2027 rollout pipeline
├── run_100_tests.py                    # 100-case deterministic test & benchmark suite
├── requirements.txt                    # Python dependencies
├── README.md                           # Full system documentation (this file)
├── .streamlit/
│   ├── config.toml                     # Headless server & port settings
│   └── credentials.toml                # Local Streamlit credentials
├── data/
│   ├── final_monthly_dataset_v1.parquet      # Cleaned monthly panel (1,454,766 rows, 2021-01..2025-10)
│   ├── future_forecasts_3_12_months.csv      # 495,477 CatBoost forecasts (direct 2025–2026 + recursive 2027)
│   ├── forecast_horizon_metrics.csv          # Validation & Test MAE/RMSE/MSE for h=1..12 vs baselines
│   ├── forecast_backtest_metrics.csv         # Held-out Test split summary metrics
│   ├── forecast_backtest_predictions.parquet # Row-level backtest predictions vs actuals
│   ├── forecast_series_eligibility.csv       # Eligibility audit across all 89,814 series
│   └── agriculture_price_forecasts_final.csv # Legacy persistence-only reference file
├── generate_pdf.py                     # Generator for Source Code & Deployment PDF
├── generate_screenshots_pdf.py         # Generator for Visual Output Screenshots PDF
└── venv/                               # Local Python 3.13 virtual environment
```

### Component Breakdown

#### 1. `forecast_pipeline.py` (ML Training & Rollout Engine)
* **Input**: `data/final_monthly_dataset_v1.parquet` (or any `.parquet`/`.csv` with `State`, `District`, `Market`, `Commodity`, `Month`, `Monthly_Avg_Price`).
* **Features (`22` total)**:
  * Categorical (`4`): `State`, `District`, `Market`, `Commodity`
  * Price & Lags (`9`): `Origin_Price`, `Origin_Observed_Days`, `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`, `change_1m`, `change_3m`, `ratio_lag12`
  * Cyclic Calendar (`8`): `target_month_num`, `target_month_sin`, `target_month_cos`, `target_year_offset`, `origin_month_num`, `origin_year`, `origin_month_sin`, `origin_month_cos`
* **Training & Evaluation Flow**:
  1. Reserves the last `3` months for validation (`2025-04..2025-06`) and final `4` months for held-out testing (`2025-07..2025-10`).
  2. Fits `CatBoostRegressor(iterations=600, depth=8, learning_rate=0.04, loss_function="RMSE")` on `log_target` for `h = 1..12` (capped at `350,000` training rows/horizon for memory safety).
  3. Logs `MAE`, `RMSE`, and `MSE` against Persistence and Seasonal-Naive (`t-12`) into `forecast_horizon_metrics.csv`.
  4. Refits all 12 deployment models on 100% of available historical targets (`Target_Month <= 2025-10-01`).
  5. Filters series requiring `>= 18` observed months and recency `<= 3` months from dataset end (`18,916 / 89,814` eligible series).
  6. Runs **Cycle 0** (direct `h=1..12`, `226,992` rows) and **Cycles 1–2** (recursive rollout through `--forecast-through 2027-12`, adding `268,485` rows for `495,477` total predictions).

#### 2. `app.py` (7-Tab Streamlit Dashboard)
| Tab | Module | Functionality |
| :--- | :--- | :--- |
| **1** | `Market overview` | Global KPIs, All-India median/mean monthly trend, latest-month price histogram, and observation volume |
| **2** | `Commodity explorer` | Drill down by Commodity → State → District → Market with Min/Median/Max price corridor, 24-month bars, and CSV download |
| **3** | `Compare commodities` | Multi-select up to 8 commodities with an interactive date slider and latest median comparison |
| **4** | `Top rankings` | Top 10 highest/lowest median-price commodities by Year/Month plus Month-on-Month (`MoM %`) gainers & decliners |
| **5** | `Future price forecasts` | **CatBoost mode** (cascading Year/Month/State/District/Market/Commodity selectors covering `2025–2027` vs Persistence baseline) + **Experimental long-range projection** (`12–36` month damped log-trend + seasonality) |
| **6** | `Model evaluation` | Interactive MAE & RMSE curves across horizons `h=1..12` for CatBoost vs Persistence vs Seasonal-Naive (`validation` / `test` splits) |
| **7** | `Data quality` | Dataset validation counts, unique series, coverage dates, source distribution, and model limitations |

---

## Benchmark & 100-Test-Case Verification Results

### Held-Out Test Split (`forecast_horizon_metrics.csv`)
* **MAE (Typical Error)**: CatBoost beats both Persistence and Seasonal-Naive at **every horizon `h = 2..12`** (e.g., `756.7` vs `783.3` at `h=2`; `1,069.3` vs `1,191.2` at `h=6`; `1,239.3` vs `1,349.2` at `h=12`). At `h=1`, Persistence is slightly lower (`534.7` vs `570.5`).
* **RMSE (Outlier-Sensitive Error)**: CatBoost beats Persistence at **`h = 5..9`**, while Persistence has lower RMSE at `h = 1..4` and `10..12` due to `exp()` amplification on occasional high-price commodity errors.

### 100-Case Verification Suite (`run_100_tests.py`, `seed=42`)
Tested across **100 sampled series** spanning **19 states** and **52 commodities**:
* **Historical Anchor Accuracy**: `100 / 100` exact match on `Last_Observed_Month` and `Last_Observed_Price` vs `final_monthly_dataset_v1.parquet`.
* **2027 Coverage & Validity**: `100 / 100` series contain all 12 months (`Jan–Dec 2027`), with `0` nulls and `0` non-positive values.
* **2027 Historical Realism**: `100 / 100` series have 2027 mean forecasts within `0.5× Hist_Min` to `1.5× Hist_Max` (median `2027 Mean / Last_Price` ratio: **`0.942×`**).
* **Held-Out Backtest vs Actual Original Data**: Mean MAE **₹785.87** (CatBoost) vs **₹846.28** (Persistence); median MAPE **15.15%** vs **15.95%**; CatBoost beats Persistence in **60 / 100** series (**60.0%**).

---

## How to Run

### 1. Launch the Dashboard
```bash
cd /Users/kshiraj/Desktop/agri_price_2
HOME=/tmp ./venv/bin/streamlit run app.py --server.port 8501
```
Open **http://127.0.0.1:8501** in your browser.

### 2. Re-run the CatBoost Pipeline (with Recursive 2027 Rollout)
```bash
cd /Users/kshiraj/Desktop/agri_price_2
./venv/bin/python forecast_pipeline.py \
  --input data/final_monthly_dataset_v1.parquet \
  --output-dir data \
  --forecast-through 2027-12
```
*(Pass `--forecast-through ""` to disable recursive rollout and output only direct `h=1..12` horizons.)*

### 3. Run the 100-Test-Case Verification Suite
```bash
cd /Users/kshiraj/Desktop/agri_price_2
./venv/bin/python run_100_tests.py
```

---

## Known Limitations
* **Historical Cutoff (`October 2025`)**: The bundled dataset ends in `2025-10`. Forecasts for `2026-11` through `2027-12` are **recursive CatBoost rollouts** generated from prior predicted prices rather than observed 2026 market arrivals. Updating `data/final_monthly_dataset_v1.parquet` with fresh Agmarknet / `api.data.gov.in` data and re-running `forecast_pipeline.py` will anchor 2027 predictions on actual 2026 observations.
* **Point Estimates Only**: Predictions do not include calibrated confidence/prediction intervals.
* **Price Levels Only**: Rankings and forecasts reflect modal wholesale prices (`₹/quintal`), not arrival volumes, production, or demand.
>>>>>>> 1a85dcc (prediction model v1)
=======
# Market_Commodity_Price_Prediction
End-to-end Indian agricultural mandi price analytics &amp; ML forecasting platform built on 1.45M+ monthly records (366 commodities). Features leakage-free lag engineering, 12 direct-horizon log-target CatBoost models, recursive 2027 rollout, temporal backtesting, a 7-tab Streamlit + Plotly dashboard, and a 100-case verification suite.
>>>>>>> 485e62f (Initial commit)
