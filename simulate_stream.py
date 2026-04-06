\
import argparse, time, numpy as np, pandas as pd, yfinance as yf

def load(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    df = df.rename_axis("Datetime").reset_index()
    df["log_close"] = np.log(df["Close"])
    df["ret"] = df["log_close"].diff()
    df["abs_ret"] = df["ret"].abs()
    return df.dropna().reset_index(drop=True)

def rolling_mad_zscore(x: pd.Series, window: int = 50) -> pd.Series:
    roll = x.rolling(window)
    med = roll.median()
    mad = roll.apply(lambda s: np.median(np.abs(s - np.median(s))), raw=True)
    mad_safe = mad.replace(0, np.nan)
    z = 0.6745 * (x - med) / mad_safe
    return z.fillna(0.0)

def cusum_events(returns: pd.Series, h: float) -> pd.Index:
    t_events = []
    s_pos = 0.0
    s_neg = 0.0
    for idx, x in returns.fillna(0).items():
        s_pos = max(0.0, s_pos + x)
        s_neg = min(0.0, s_neg + x)
        if s_pos > h:
            s_pos = 0.0; t_events.append(idx)
        elif s_neg < -h:
            s_neg = 0.0; t_events.append(idx)
    return pd.Index(t_events)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="QQQ")
    p.add_argument("--period", default="5d")
    p.add_argument("--interval", default="1m")
    p.add_argument("--detector", choices=["madz","cusum"], default="madz")
    p.add_argument("--mad_win", type=int, default=50)
    p.add_argument("--mad_thresh", type=float, default=5.0)
    p.add_argument("--cusum_mult", type=float, default=3.0)
    p.add_argument("--sleep", type=float, default=0.15, help="seconds between ticks")
    args = p.parse_args()

    df = load(args.ticker, args.period, args.interval)
    if df.empty:
        print("No data returned. Try a different ticker/period/interval.")
        return

    if args.detector == "madz":
        z = rolling_mad_zscore(df["abs_ret"], window=args.mad_win)
        for i in range(len(df)):
            if z.iloc[i] > args.mad_thresh:
                row = df.iloc[i]
                print(f"⚡ {row['Datetime']} MAD-Z alert | price={row['Close']:.2f} | z={z.iloc[i]:.2f}")
            time.sleep(args.sleep)
    else:
        sigma = df["ret"].std()
        h = args.cusum_mult * sigma if sigma and not np.isnan(sigma) else 0.002
        events = set(cusum_events(df["ret"], h=h))
        for i in range(len(df)):
            if i in events:
                row = df.iloc[i]
                print(f"⚡ {row['Datetime']} CUSUM alert | price={row['Close']:.2f}")
            time.sleep(args.sleep)

if __name__ == "__main__":
    main()
