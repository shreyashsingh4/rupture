# Rupture — Real‑Time Micro‑Volatility Detector

Short, aggressive name. Purpose-built to spot **sudden, ultra-short spikes/drops** in price (micro-volatility)
and raise an early alert. Includes a Streamlit dashboard and a console simulator.

## Live Demo: https://rupture.streamlit.app

## What this prototype does
- Downloads intraday data (default: `QQQ`) via `yfinance`
- Computes **log-returns**, **EMA micro-volatility**, rolling **MAD Z-score**
- Offers 3 detectors: **MAD-Z**, **CUSUM**, **IsolationForest**
- Plots price with anomaly markers + volatility panel
- Optional streaming **simulation** that prints live alerts to the console

> ⚠️ This is a **POC**. It uses public Yahoo Finance data, which may be delayed or throttled. For real use, wire it to a real-time feed.

## Quickstart

```bash
# 1) Create venv (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run dashboard
streamlit run app.py

# 4) (Optional) Run console simulator
python simulate_stream.py --ticker QQQ --interval 1m --period 5d --detector madz
```

## Detectors
- **MAD-Z**: Robust z-score using rolling Median Absolute Deviation of |returns|.
- **CUSUM**: Change-point style filter (Lopez de Prado style) on returns.
- **IsolationForest**: Unsupervised anomaly detection on simple features.

## Parameters to tune
- Rolling window sizes (e.g., 50 for MAD-Z)
- Thresholds (e.g., z > 5.0, CUSUM h = 3×σ)
- EMA span for micro-volatility

## Resume bullets (example)
- Built **Rupture**, a real-time micro‑volatility detector that flags sub-minute price shocks using **CUSUM**, **robust MAD‑Z**, and **IsolationForest**, visualized in a **Streamlit** dashboard (Plotly).
- Engineered a streaming simulation over intraday **Nasdaq‑100** proxy (QQQ) with anomaly scoring and alerting, showcasing **time‑series ML**, **market‑microstructure features**, and **production‑ready** parameterization.

## Why this matters (Nasdaq relevance)
- Flash crashes / micro-spikes can propagate volatility; early detection helps risk desks, market surveillance, and liquidity providers.

