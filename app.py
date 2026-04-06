\
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
import yfinance as yf

st.set_page_config(page_title="Rupture — Micro-Vol Detector", layout="wide")

# ----------------- Helpers -----------------
@st.cache_data(show_spinner=False)
def load_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    df = df.rename_axis("Datetime").reset_index()
    if "Close" not in df.columns or df.empty:
        return pd.DataFrame()
    df["log_close"] = np.log(df["Close"])
    df["ret"] = df["log_close"].diff()
    df["abs_ret"] = df["ret"].abs()
    # Micro-volatility proxy: EMA of squared returns
    df["vol_ema"] = df["ret"].pow(2).ewm(span=32, adjust=False).mean().apply(np.sqrt)
    return df.dropna().reset_index(drop=True)

def rolling_mad_zscore(x: pd.Series, window: int = 50) -> pd.Series:
    # Robust z on absolute returns (median + MAD)
    roll = x.rolling(window)
    med = roll.median()
    mad = roll.apply(lambda s: np.median(np.abs(s - np.median(s))), raw=True)
    # avoid division by zero
    mad_safe = mad.replace(0, np.nan)
    z = 0.6745 * (x - med) / mad_safe
    return z.fillna(0.0)

def cusum_events(returns: pd.Series, h: float) -> pd.Index:
    # Lopez de Prado style CUSUM filter
    t_events = []
    s_pos = 0.0
    s_neg = 0.0
    for idx, x in returns.fillna(0).items():
        s_pos = max(0.0, s_pos + x)
        s_neg = min(0.0, s_neg + x)
        if s_pos > h:
            s_pos = 0.0
            t_events.append(idx)
        elif s_neg < -h:
            s_neg = 0.0
            t_events.append(idx)
    return pd.Index(t_events)

def isolation_forest_anoms(df: pd.DataFrame, window: int = 200, contamination: float = 0.01) -> pd.Series:
    # Features: abs_ret, vol_ema; fit on first 'window' points, score rest
    if len(df) < window + 10:
        window = max(50, int(len(df) * 0.6))
    feats = df[["abs_ret", "vol_ema"]].values
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    model.fit(feats[:window])
    score = -model.decision_function(feats)  # higher = more anomalous
    return pd.Series(score, index=df.index)

def rupture_score(df: pd.DataFrame) -> pd.Series:
    # Combine normalized abs_ret and vol_ema delta into a 0..100 score
    
    # Robust MAD calculation for abs_ret
    mad_abs_ret = (df["abs_ret"] - df["abs_ret"].median()).abs().median()
    x1 = (df["abs_ret"] - df["abs_ret"].median()) / (mad_abs_ret + 1e-9)

    # Robust MAD calculation for vol_delta
    vol_delta = df["vol_ema"].diff().abs().fillna(0)
    mad_vol = (vol_delta - vol_delta.median()).abs().median()
    x2 = (vol_delta - vol_delta.median()) / (mad_vol + 1e-9)

    raw = (x1.clip(lower=0) + x2.clip(lower=0))
    norm = 100 * (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    return norm.fillna(0.0)


# ----------------- UI -----------------
st.title("Rupture — Real‑Time Micro‑Volatility Detector")

with st.sidebar:
    st.header("Controls")
    ticker = st.text_input("Ticker", value="QQQ", help="Try: QQQ, AAPL, MSFT, NVDA")
    interval = st.selectbox("Interval", ["1m","2m","5m","15m","30m","60m"], index=0)
    period = st.selectbox("Lookback", ["1d","2d","5d","7d","14d","30d"], index=2)
    detector = st.selectbox("Detector", ["MAD-Z","CUSUM","IsolationForest"], index=0)
    # Detector params
    mad_win = st.slider("MAD window", min_value=20, max_value=200, value=50, step=5)
    mad_thresh = st.slider("MAD z-threshold", min_value=3.0, max_value=12.0, value=5.0, step=0.5)
    cusum_mult = st.slider("CUSUM h (×σ)", min_value=1.0, max_value=6.0, value=3.0, step=0.5)
    if_contam = st.slider("IF contamination", min_value=0.001, max_value=0.05, value=0.01, step=0.001)
    do_stream = st.checkbox("Simulate streaming (playback)", value=False)

df = load_data(ticker, period, interval)
if df.empty:
    st.warning("No data returned. Try a different ticker/interval/period.")
    st.stop()

# Compute detector signals
df["mad_z"] = rolling_mad_zscore(df["abs_ret"], window=mad_win)
sigma = df["ret"].std()
h = cusum_mult * sigma if sigma and not np.isnan(sigma) else 0.002
cusum_idx = cusum_events(df["ret"], h=h)
df["cusum_flag"] = 0
df.loc[cusum_idx, "cusum_flag"] = 1

df["if_score"] = isolation_forest_anoms(df, window=min(300, max(60, len(df)//2)), contamination=if_contam)
df["rupture"] = rupture_score(df)

# Select active anomalies
if detector == "MAD-Z":
    anoms = df.index[df["mad_z"] > mad_thresh]
    anom_score = (df["mad_z"] / (mad_thresh+1e-9)).clip(0, 10)
elif detector == "CUSUM":
    anoms = df.index[df["cusum_flag"] == 1]
    anom_score = (df["abs_ret"] / (df["abs_ret"].median()+1e-9)).clip(0, 10)
else:
    # IsolationForest: top 1% as anomalies (or contamination)
    cutoff = np.quantile(df["if_score"], 1 - if_contam)
    anoms = df.index[df["if_score"] >= cutoff]
    anom_score = (df["if_score"] / (cutoff+1e-9)).clip(0, 10)

# ----------------- Plot -----------------
price_fig = go.Figure()
price_fig.add_trace(go.Candlestick(
    x=df["Datetime"],
    open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
    name="Price"
))

# anomaly markers
price_fig.add_trace(go.Scatter(
    x=df.loc[anoms, "Datetime"],
    y=df.loc[anoms, "Close"],
    mode="markers",
    marker=dict(size=8, symbol="triangle-up"),
    name="Anomaly"
))

price_fig.update_layout(
    height=500, margin=dict(l=40,r=20,t=40,b=40),
    xaxis_title="Time", yaxis_title="Price"
)

vol_fig = go.Figure()
vol_fig.add_trace(go.Scatter(
    x=df["Datetime"], y=df["vol_ema"], mode="lines", name="Vol EMA"
))
vol_fig.add_trace(go.Scatter(
    x=df["Datetime"], y=df["rupture"], mode="lines", name="Rupture Score (0-100)",
    yaxis="y2"
))
vol_fig.update_layout(
    height=300, margin=dict(l=40,r=20,t=20,b=30),
    xaxis_title="Time", yaxis_title="Vol EMA",
    yaxis2=dict(overlaying="y", side="right", title="Rupture Score")
)

col1, col2 = st.columns([3,2])
with col1:
    st.subheader(f"{ticker} — Price & Anomalies ({detector})")
    st.plotly_chart(price_fig, use_container_width=True)
with col2:
    st.subheader("Volatility & Rupture Score")
    st.plotly_chart(vol_fig, use_container_width=True)

st.caption(f"Detected {len(anoms)} anomaly points • Interval {interval}, Lookback {period}, Detector: {detector}")

# ----------------- Streaming Simulation -----------------
if do_stream:
    st.subheader("Simulation: streaming alerts")
    placeholder = st.empty()
    fired = 0
    for i in range(len(df)):
        row = df.iloc[i]
        is_anom = i in set(anoms)
        if is_anom:
            fired += 1
            placeholder.info(
                f"⚡ [{row['Datetime']}] RUpture alert ({detector}) | Price={row['Close']:.2f} | "
                f"Score={anom_score.iloc[i]:.2f}"
            )
            time.sleep(0.1)
    if fired == 0:
        st.write("No alerts fired with current parameters. Try lowering thresholds or changing the detector.")
