from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="AgriPrice | Market Intelligence", page_icon="", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1600px}
[data-testid="stMetric"]{background:rgba(120,140,120,.08);border:1px solid rgba(120,140,120,.18);padding:13px 15px;border-radius:12px}
.hero{padding:1.2rem 1.5rem;border-radius:17px;background:linear-gradient(120deg,rgba(31,92,65,.16),rgba(198,157,74,.12));border:1px solid rgba(90,120,90,.22);margin-bottom:1rem}
.small-muted{color:#7b8490;font-size:.9rem}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Agricultural Market Price Analyzer</h1><p>Historical trends, commodity comparisons, market rankings, model evaluation, and future price projections.</p></div>', unsafe_allow_html=True)

DATA_PATH = DATA_DIR / "final_monthly_dataset_v1.parquet"
MODEL_FORECAST_PATH = DATA_DIR / "future_forecasts_3_12_months.parquet"
HORIZON_METRICS_PATH = DATA_DIR / "forecast_horizon_metrics.csv"
BACKTEST_METRICS_PATH = DATA_DIR / "forecast_backtest_metrics.csv"
REFERENCE_FORECAST_PATH = DATA_DIR / "agriculture_price_forecasts_final.csv"

@st.cache_data(show_spinner="Loading bundled market data…")
def load_data(path, mtime):
    df = pd.read_parquet(path)
    aliases = {str(c).lower(): c for c in df.columns}
    def get(*names):
        for n in names:
            if n.lower() in aliases: return aliases[n.lower()]
        return None
    mapping = {
        "state": get("State", "state_name"), "district": get("District", "district_name"),
        "market": get("Market", "market_center"), "commodity": get("Commodity"),
        "month": get("Month", "report_date", "Arrival_Date"),
        "price": get("Monthly_Avg_Price", "modal_price", "Modal_Price", "price"),
        "observed_days": get("Observed_Days"), "source": get("Source")
    }
    if any(mapping[k] is None for k in ["state", "district", "market", "commodity", "month", "price"]):
        raise ValueError(f"Dataset columns are not recognized: {list(df.columns)}")
    df = df.rename(columns={v:k for k,v in mapping.items() if v and v != k})
    for c in ["state", "district", "market", "commodity"]:
        df[c] = df[c].fillna("Unknown").astype(str).str.strip()
    df["month"] = pd.to_datetime(df["month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    if "observed_days" not in df: df["observed_days"] = np.nan
    if "source" not in df: df["source"] = "Unknown"
    df["observed_days"] = pd.to_numeric(df["observed_days"], errors="coerce")
    df = df.dropna(subset=["month", "price"])
    df = df[df["price"] > 0].copy()
    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    return df

@st.cache_data(show_spinner=False)
def read_table_cached(path, mtime):
    if str(path).lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)

def load_optional(path):
    target = path if path.exists() else path.with_suffix(".csv")
    if target.exists():
        try: return read_table_cached(str(target), target.stat().st_mtime)
        except Exception as e: st.warning(f"Could not read {target.name}: {e}")
    return None

def money(x):
    return "—" if pd.isna(x) else f"₹{x:,.0f}"

def clean_label(x): return str(x).replace("_", " ").strip()

def filtered_frame(df, filters):
    out = df
    for col, value in filters.items():
        if value != "All": out = out[out[col] == value]
    return out

def forecast_extrapolation(history, months=24):
    """Experimental, damped log-trend + historical month-of-year adjustment. Not a trained ML forecast."""
    h = history[["month", "price"]].dropna().sort_values("month").copy()
    h = h.groupby("month", as_index=False)["price"].median()
    if len(h) < 12: return pd.DataFrame(columns=["month", "forecast_price", "forecast_type"])
    last_month = h.month.max()
    last_price = float(h.iloc[-1].price)
    recent = h.tail(24).copy()
    # Robust average annual log growth, based on exact 12-month comparisons when available.
    lookup = h.set_index("month")["price"]
    yoy = []
    for _, row in recent.iterrows():
        prev_month = row["month"] - pd.DateOffset(months=12)
        if prev_month in lookup.index and lookup.loc[prev_month] > 0 and row["price"] > 0:
            yoy.append(np.log(row["price"] / lookup.loc[prev_month]) / 12.0)
    if yoy:
        monthly_log_growth = float(np.clip(np.median(yoy), -0.03, 0.03))
    else:
        vals = np.log(recent.price.clip(lower=1e-6).to_numpy())
        monthly_log_growth = float(np.clip(np.median(np.diff(vals)), -0.03, 0.03)) if len(vals) > 2 else 0.0
    # Seasonal index from each month's median relative to the full-history median, shrink toward 1.
    overall = float(h.price.median())
    month_medians = h.groupby(h.month.dt.month).price.median()
    seasonal = {}
    for m in range(1, 13):
        raw_idx = float(month_medians.get(m, overall) / overall) if overall > 0 else 1.0
        seasonal[m] = 0.65 * raw_idx + 0.35
    rows = []
    for step in range(1, months + 1):
        target = last_month + pd.DateOffset(months=step)
        damp = 0.92 ** (step - 1)
        base = last_price * np.exp(monthly_log_growth * sum(0.92 ** (j - 1) for j in range(1, step + 1)))
        pred = max(1.0, base * seasonal[target.month])
        rows.append({"month": target, "forecast_price": pred, "forecast_type": "Experimental trend + seasonality extrapolation", "horizon_months": step})
    return pd.DataFrame(rows)

if not DATA_PATH.exists():
    st.error("Bundled historical dataset is missing. Keep the data/ folder beside app.py; you should not need to upload the dataset again.")
    st.stop()
try:
    data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as e:
    st.error(f"Could not load bundled dataset: {e}")
    st.stop()
model_fc = load_optional(MODEL_FORECAST_PATH)
horizon_metrics = load_optional(HORIZON_METRICS_PATH)
backtest_metrics = load_optional(BACKTEST_METRICS_PATH)
reference_fc = load_optional(REFERENCE_FORECAST_PATH)

# Normalize bundled CatBoost forecasts.
if model_fc is not None:
    model_fc.columns = [str(c).strip() for c in model_fc.columns]
    for c in ["Last_Observed_Month", "Forecast_Month", "Dataset_Latest_Month"]:
        if c in model_fc: model_fc[c] = pd.to_datetime(model_fc[c], errors="coerce")
    for c in ["CatBoost_Forecast", "Persistence_Baseline", "Last_Observed_Price"]:
        if c in model_fc: model_fc[c] = pd.to_numeric(model_fc[c], errors="coerce")
    for c in ["State", "District", "Market", "Commodity"]:
        if c in model_fc: model_fc[c] = model_fc[c].fillna("Unknown").astype(str)

latest_data_month = data.month.max()
months_old = max(0, (pd.Timestamp.today().to_period("M") - latest_data_month.to_period("M")).n)
with st.sidebar:
    st.header("Market filters")
    st.caption("Data files are bundled with this app and load automatically. No repeated uploads needed.")
    states = ["All"] + sorted(data.state.unique().tolist())
    state = st.selectbox("State", states)
    d1 = data if state == "All" else data[data.state == state]
    district = st.selectbox("District", ["All"] + sorted(d1.district.unique().tolist()))
    d2 = d1 if district == "All" else d1[d1.district == district]
    market = st.selectbox("Market", ["All"] + sorted(d2.market.unique().tolist()))
    d3 = d2 if market == "All" else d2[d2.market == market]
    commodity = st.selectbox("Commodity", ["All"] + sorted(d3.commodity.unique().tolist()))
    filtered = filtered_frame(data, {"state":state,"district":district,"market":market,"commodity":commodity})
    st.divider()
    st.caption(f"Dataset coverage: {data.month.min():%b %Y} – {latest_data_month:%b %Y}")

tabs = st.tabs(["Market overview", "Commodity explorer", "Compare commodities", "Top rankings", "Future price forecasts", "Model evaluation", "Data quality"])

with tabs[0]:
    st.subheader("Market overview")
    a,b,c,d = st.columns(4)
    a.metric("Monthly records", f"{len(filtered):,}")
    b.metric("Commodities", f"{filtered.commodity.nunique():,}")
    c.metric("Markets", f"{filtered.market.nunique():,}")
    d.metric("States", f"{filtered.state.nunique():,}")
    st.caption(f"Source file: {DATA_PATH.name} · Prices shown in the source dataset's price unit (expected ₹/quintal).")
    if not filtered.empty:
        left,right = st.columns([1.5,1])
        with left:
            trend = filtered.groupby("month",as_index=False).agg(Median_Price=("price","median"),Mean_Price=("price","mean"),Records=("price","size"))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=trend.month,y=trend.Median_Price,name="Median price",mode="lines+markers"))
            fig.add_trace(go.Scatter(x=trend.month,y=trend.Mean_Price,name="Mean price",mode="lines"))
            fig.update_layout(title="Historical monthly price trend",xaxis_title="Month",yaxis_title="Price (₹/quintal)",legend_title="Statistic")
            st.plotly_chart(fig,width="stretch")
        with right:
            latest = filtered[filtered.month == filtered.month.max()]
            st.plotly_chart(px.histogram(latest,x="price",nbins=35,title=f"Latest-month price distribution ({latest.month.max():%b %Y})",labels={"price":"Price (₹/quintal)"}),width="stretch")
            st.plotly_chart(px.area(trend,x="month",y="Records",title="Records by month"),width="stretch")

with tabs[1]:
    st.subheader("Commodity explorer")
    commodities = sorted(data.commodity.unique().tolist())
    selected_com = st.selectbox("Commodity",commodities,key="explore_commodity")
    q = data[data.commodity == selected_com]
    s1,s2 = st.columns(2)
    with s1: ex_state = st.selectbox("State",["All"]+sorted(q.state.unique().tolist()),key="explore_state")
    if ex_state != "All": q = q[q.state == ex_state]
    with s2: ex_district = st.selectbox("District",["All"]+sorted(q.district.unique().tolist()),key="explore_district")
    if ex_district != "All": q = q[q.district == ex_district]
    ex_market = st.selectbox("Market",["All"]+sorted(q.market.unique().tolist()),key="explore_market")
    if ex_market != "All": q = q[q.market == ex_market]
    if q.empty: st.info("No observations match this selection.")
    else:
        trend = q.groupby("month",as_index=False).agg(Median_Price=("price","median"),Mean_Price=("price","mean"),Min_Price=("price","min"),Max_Price=("price","max"),Market_Count=("market","nunique"))
        last = trend.iloc[-1]
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Latest median",money(last.Median_Price)); m2.metric("Latest month",last.month.strftime("%b %Y")); m3.metric("Markets",f"{q.market.nunique():,}"); m4.metric("History rows",f"{len(q):,}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend.month,y=trend.Max_Price,name="Monthly maximum",line=dict(width=1,dash="dot")))
        fig.add_trace(go.Scatter(x=trend.month,y=trend.Min_Price,name="Monthly minimum",fill="tonexty",line=dict(width=1,dash="dot")))
        fig.add_trace(go.Scatter(x=trend.month,y=trend.Median_Price,name="Median price",line=dict(width=3)))
        fig.update_layout(title=f"{selected_com}: historical price range",xaxis_title="Month",yaxis_title="Price (₹/quintal)")
        st.plotly_chart(fig,width="stretch")
        st.plotly_chart(px.bar(trend.tail(24),x="month",y="Median_Price",title="Latest 24 months: median price",labels={"month":"Month","Median_Price":"Median price (₹/quintal)"}),width="stretch")
        st.dataframe(trend.sort_values("month",ascending=False),width="stretch",hide_index=True)
        st.download_button("Download commodity history",trend.to_csv(index=False).encode(),file_name=f"{selected_com.lower().replace(' ','_')}_history.csv",mime="text/csv")

with tabs[2]:
    st.subheader("Compare commodity prices")
    st.caption("Choose commodities to compare their monthly median prices. Cross-commodity comparisons are meaningful only when units and grades are comparable.")
    options = sorted(data.commodity.unique().tolist())
    defaults = [x for x in ["onion","potato","tomato","wheat","rice"] if x in options][:4]
    chosen = st.multiselect("Commodities to compare (up to 8)",options,default=defaults[:4],max_selections=8)
    date_min,date_max = data.month.min(),data.month.max()
    start_date,end_date = st.slider("Date range",min_value=date_min.to_pydatetime(),max_value=date_max.to_pydatetime(),value=(max(date_min,date_max-pd.DateOffset(years=3)).to_pydatetime(),date_max.to_pydatetime()),format="YYYY-MM")
    if chosen:
        comp = data[data.commodity.isin(chosen)&(data.month>=pd.Timestamp(start_date))&(data.month<=pd.Timestamp(end_date))]
        comp = comp.groupby(["month","commodity"],as_index=False).agg(Median_Price=("price","median"))
        st.plotly_chart(px.line(comp,x="month",y="Median_Price",color="commodity",markers=True,title="Monthly median price comparison",labels={"month":"Month","Median_Price":"Median price (₹/quintal)"}),width="stretch")
        latest_comp = comp.sort_values("month").groupby("commodity",as_index=False).tail(1).sort_values("Median_Price",ascending=False)
        st.plotly_chart(px.bar(latest_comp,x="commodity",y="Median_Price",title="Latest available median price by commodity",labels={"commodity":"Commodity","Median_Price":"Median price (₹/quintal)"}),width="stretch")
        st.dataframe(latest_comp,width="stretch",hide_index=True)
    else: st.info("Select at least one commodity.")

with tabs[3]:
    st.subheader("Commodity rankings")
    r1,r2 = st.columns(2)
    with r1: rank_year = st.selectbox("Year",sorted(data.year.unique().tolist(),reverse=True),key="rank_year")
    with r2: rank_month = st.selectbox("Month",list(range(1,13)),format_func=lambda x:pd.Timestamp(2000,x,1).strftime("%B"),key="rank_month")
    rd = data[(data.year==rank_year)&(data.month_num==rank_month)]
    if rd.empty:
        st.info("No records for this month and year. Choose another period.")
    else:
        rank = rd.groupby("commodity",as_index=False).agg(Median_Price=("price","median"),Mean_Price=("price","mean"),Markets=("market","nunique"),Observations=("price","size"))
        top = rank.nlargest(10,"Median_Price").sort_values("Median_Price")
        st.plotly_chart(px.bar(top,x="Median_Price",y="commodity",orientation="h",title=f"10 highest median-price commodities · {pd.Timestamp(2000,rank_month,1):%B} {rank_year}",labels={"Median_Price":"Median price (₹/quintal)","commodity":"Commodity"}),width="stretch")
        low = rank.nsmallest(10,"Median_Price").sort_values("Median_Price",ascending=False)
        st.plotly_chart(px.bar(low,x="Median_Price",y="commodity",orientation="h",title="10 lowest median-price commodities",labels={"Median_Price":"Median price (₹/quintal)","commodity":"Commodity"}),width="stretch")
        st.dataframe(rank.sort_values("Median_Price",ascending=False),width="stretch",hide_index=True)
        st.download_button("Download rankings",rank.sort_values("Median_Price",ascending=False).to_csv(index=False).encode(),file_name=f"commodity_rankings_{rank_year}_{rank_month:02d}.csv",mime="text/csv")
    # Recent movers and volatility, based on the last 12 months of observations.
    cutoff = latest_data_month - pd.DateOffset(months=12)
    recent = data[data.month>=cutoff].groupby(["commodity","month"],as_index=False).price.median().sort_values("month")
    piv = recent.pivot(index="commodity",columns="month",values="price")
    if piv.shape[1] >= 2:
        change = ((piv.iloc[:,-1]/piv.iloc[:,-2])-1)*100
        movers = change.replace([np.inf,-np.inf],np.nan).dropna().sort_values(ascending=False)
        movers_df = movers.rename("MoM_Change_Pct").reset_index()
        a,b = st.columns(2)
        with a: st.plotly_chart(px.bar(movers_df.head(10).sort_values("MoM_Change_Pct"),x="MoM_Change_Pct",y="commodity",orientation="h",title="Largest latest-month price increases (%)"),width="stretch")
        with b: st.plotly_chart(px.bar(movers_df.tail(10),x="MoM_Change_Pct",y="commodity",orientation="h",title="Largest latest-month price decreases (%)"),width="stretch")
        st.caption("Movers are based on changes between the last two available dataset months per commodity; sparse coverage can affect the ranking.")

with tabs[4]:
    st.subheader("Future price forecasts")
    forecast_mode = st.radio("Forecast method", ["CatBoost model (available horizons)", "Experimental long-range projection"], horizontal=True)
    if forecast_mode.startswith("CatBoost"):
        if model_fc is None:
            st.error("The bundled CatBoost forecast CSV is missing from data/.")
        else:
            f0 = model_fc.copy()
            required_fc = {"Forecast_Month", "CatBoost_Forecast", "Persistence_Baseline", "State", "District", "Market", "Commodity"}
            missing_fc = required_fc - set(f0.columns)
            if missing_fc:
                st.error(f"Forecast CSV is missing required columns: {sorted(missing_fc)}")
            else:
                # Normalize labels consistently; cascade every selector from the previous selection.
                for col in ["State", "District", "Market", "Commodity"]:
                    f0[col] = f0[col].fillna("").astype(str).str.strip()
                    f0[col + "_key"] = f0[col].str.casefold().str.replace(r"\s+", " ", regex=True)
                f0["Forecast_Month"] = pd.to_datetime(f0["Forecast_Month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
                f0["CatBoost_Forecast"] = pd.to_numeric(f0["CatBoost_Forecast"], errors="coerce")
                f0["Persistence_Baseline"] = pd.to_numeric(f0["Persistence_Baseline"], errors="coerce")
                f0 = f0.dropna(subset=["Forecast_Month", "CatBoost_Forecast", "Persistence_Baseline"])
                # Exclude obvious placeholder/corrupt labels from forecast dropdowns.
                bad_labels = {"", "unknown", "none", "nan", "null", "a lot"}
                f0 = f0[~f0["Market_key"].isin(bad_labels)].copy()
                years = sorted(f0.Forecast_Month.dt.year.unique().tolist())
                if not years:
                    st.info("No usable forecasts were found in the forecast file.")
                else:
                    year = st.selectbox("Forecast year", years, key="cat_year")
                    fy = f0[f0.Forecast_Month.dt.year == year].copy()
                    months = sorted(fy.Forecast_Month.unique())
                    month_options = [pd.Timestamp(x) for x in months]
                    selected_month = st.selectbox("Forecast month", month_options, format_func=lambda x: x.strftime("%B %Y"), key="cat_forecast_month")
                    # Cascade: state -> district -> market -> commodity.
                    state_opts = sorted(fy.State.unique().tolist(), key=str.casefold)
                    fc_state = st.selectbox("Forecast state", state_opts, key="forecast_state_cascade")
                    fs = fy[fy.State_key == fc_state.casefold()].copy()
                    district_opts = sorted(fs.District.unique().tolist(), key=str.casefold)
                    fc_district = st.selectbox("Forecast district", district_opts, key="forecast_district_cascade")
                    fd = fs[fs.District_key == fc_district.casefold()].copy()
                    market_opts = sorted(fd.Market.unique().tolist(), key=str.casefold)
                    fc_market = st.selectbox("Forecast market", market_opts, key="forecast_market_cascade")
                    fm = fd[fd.Market_key == fc_market.casefold()].copy()
                    commodity_opts = sorted(fm.Commodity.unique().tolist(), key=str.casefold)
                    fc_commodity = st.selectbox("Forecast commodity", commodity_opts, key="forecast_commodity_cascade")
                    selected_key = pd.Timestamp(selected_month)
                    selected_series = fm[fm.Commodity_key == fc_commodity.casefold()].copy()
                    selected_series = selected_series.sort_values("Forecast_Month")
                    selected_row = selected_series[selected_series.Forecast_Month == selected_key]
                    if selected_row.empty:
                        st.info(f"No forecast is available for {fc_commodity} in {selected_key:%B %Y} for this market.")
                    else:
                        row = selected_row.iloc[0]
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Predicted price", money(row.CatBoost_Forecast), help="CatBoost point estimate; not a guaranteed price.")
                        c2.metric("Last-price baseline", money(row.Persistence_Baseline))
                        c3.metric("Forecast month", selected_key.strftime("%B %Y"))
                        st.caption(f"{fc_commodity.title()} · {fc_market.title()} · {fc_district.title()}, {fc_state.title()} · prices in ₹/quintal where that is the source unit.")
                        # Show the chosen month as a highlighted point alongside the full available forecast path.
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=selected_series.Forecast_Month, y=selected_series.CatBoost_Forecast, name="CatBoost forecast", mode="lines+markers"))
                        fig.add_trace(go.Scatter(x=selected_series.Forecast_Month, y=selected_series.Persistence_Baseline, name="Persistence baseline", mode="lines+markers", line=dict(dash="dash")))
                        fig.add_trace(go.Scatter(x=[selected_key], y=[row.CatBoost_Forecast], name="Selected month", mode="markers", marker=dict(size=13, symbol="star")))
                        fig.update_layout(title=f"{fc_commodity.title()} price forecast · {fc_market.title()}", xaxis_title="Forecast month", yaxis_title="Price (₹/quintal)")
                        st.plotly_chart(fig, width="stretch")
                        show_cols = [c for c in ["State", "District", "Market", "Commodity", "Last_Observed_Month", "Last_Observed_Price", "Forecast_Horizon_Months", "Forecast_Month", "CatBoost_Forecast", "Persistence_Baseline", "Forecast_Status", "Dataset_Currentness_Warning"] if c in selected_series.columns]
                        st.markdown("#### Forecast values by month")
                        st.dataframe(selected_series[show_cols].sort_values("Forecast_Month"), width="stretch", hide_index=True)
                        st.download_button("Download this market's forecasts", selected_series[show_cols].to_csv(index=False).encode(), file_name=f"forecast_{fc_commodity.lower().replace(' ','_')}_{fc_market.lower().replace(' ','_')}.csv", mime="text/csv")
    else:
        st.caption("Experimental trend/seasonality extrapolation is not the trained CatBoost model and may be inaccurate, especially several years ahead.")
        fc_com = st.selectbox("Commodity for long-range projection", sorted(data.commodity.unique()), key="long_com")
        sub = data[data.commodity == fc_com]
        a, b = st.columns(2)
        with a: fc_state = st.selectbox("State", ["All"] + sorted(sub.state.unique()), key="long_state")
        if fc_state != "All": sub = sub[sub.state == fc_state]
        with b: fc_district = st.selectbox("District", ["All"] + sorted(sub.district.unique()), key="long_district")
        if fc_district != "All": sub = sub[sub.district == fc_district]
        fc_market = st.selectbox("Market", ["All"] + sorted(sub.market.unique()), key="long_market")
        if fc_market != "All": sub = sub[sub.market == fc_market]
        max_months = st.slider("Forecast length (months)", 12, 36, 24, step=3)
        if sub.empty: st.info("No history for this selection.")
        else:
            hist = sub.groupby("month", as_index=False).price.median()
            projection = forecast_extrapolation(hist, max_months)
            if projection.empty: st.warning("At least 12 months of observations are required for an experimental projection.")
            else:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=hist.month, y=hist.price, name="Historical median", mode="lines"))
                fig.add_trace(go.Scatter(x=projection.month, y=projection.forecast_price, name="Experimental projection", mode="lines+markers", line=dict(dash="dash")))
                fig.update_layout(title=f"{fc_com}: historical prices and experimental projection", xaxis_title="Month", yaxis_title="Price (₹/quintal)")
                st.plotly_chart(fig, width="stretch")
                st.dataframe(projection, width="stretch", hide_index=True)
                st.download_button("Download experimental projection", projection.to_csv(index=False).encode(), file_name=f"experimental_forecast_{fc_com.lower().replace(' ','_')}.csv", mime="text/csv")

with tabs[5]:
    st.subheader("Model evaluation")
    if horizon_metrics is not None and {"Model","Horizon_Months","Split","MAE","RMSE"}.issubset(horizon_metrics.columns):
        split = st.selectbox("Evaluation split",sorted(horizon_metrics.Split.dropna().unique()),index=sorted(horizon_metrics.Split.dropna().unique()).index("test") if "test" in set(horizon_metrics.Split.dropna()) else 0)
        met = horizon_metrics[horizon_metrics.Split==split].copy()
        st.caption("Lower MAE/RMSE is better. Seasonal-naive metrics may use fewer rows because a 12-month lag is unavailable for some series.")
        st.plotly_chart(px.line(met,x="Horizon_Months",y="MAE",color="Model",markers=True,title=f"MAE by forecast horizon · {split}"),width="stretch")
        st.plotly_chart(px.line(met,x="Horizon_Months",y="RMSE",color="Model",markers=True,title=f"RMSE by forecast horizon · {split}"),width="stretch")
        st.dataframe(met.sort_values(["Horizon_Months","MAE"]),width="stretch",hide_index=True)
    else:
        st.info("Bundled horizon metrics are unavailable.")
    if backtest_metrics is not None:
        st.markdown("#### Backtest metric file")
        st.dataframe(backtest_metrics,width="stretch",hide_index=True)

with tabs[6]:
    st.subheader("Data quality and limitations")
    stats = pd.DataFrame([
        {"Metric":"Rows after basic validation","Value":f"{len(data):,}"},
        {"Metric":"Unique commodities","Value":f"{data.commodity.nunique():,}"},
        {"Metric":"Unique market–commodity combinations","Value":f"{data.groupby(['state','district','market','commodity']).ngroups:,}"},
        {"Metric":"First month","Value":data.month.min().strftime("%b %Y")},
        {"Metric":"Latest month","Value":latest_data_month.strftime("%b %Y")},
        {"Metric":"Dataset age in months","Value":str(months_old)},
    ])
    st.dataframe(stats,width="stretch",hide_index=True)
    st.markdown("""
- Historical comparisons use monthly median/mean values calculated from the bundled cleaned dataset.
- Commodity rankings reflect **price levels**, not production, arrivals, demand, or total market value.
- Cross-commodity comparisons are only fair when price units and grades are comparable.
- CatBoost projections are point predictions and do not include calibrated prediction intervals.
- Long-range projections are experimental extrapolations, not the CatBoost model and not validated beyond the tested horizons.
- The bundled data ends in October 2025. Refresh it with current official market observations before using the dashboard for real buying/selling decisions.
""")
    if "source" in data:
        st.plotly_chart(px.bar(data.source.value_counts().rename_axis("Source").reset_index(name="Rows"),x="Source",y="Rows",title="Rows by source"),width="stretch")

st.divider()
st.caption("AgriPrice Market Intelligence · Exploratory decision support. Verify current mandi prices with official sources before making trading decisions.")
