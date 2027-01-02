import json 

from datetime import datetime, timezone 

from pathlib import Path 

 

import numpy as np 

import pandas as pd 

import yfinance as yf 

 

EQUITIES = [“AAPL”, “MSFT”, “NVDA”, “JPM”, “XOM”] 

BENCHMARK = “SPY” 

CROSS_ASSETS = { 

    “Gold”: “GC=F”, 

    “EURUSD”: “EURUSD=X”, 

    “Bonds”: “TLT”, 

    “Dollar”: “UUP”, 

} 

DATA_DIR = Path(“data”) 

DATA_DIR.mkdir(exist_ok=True) 

 

 

def fetch_close(tickers, start=”2019-01-01”): 

    df = yf.download(tickers, start=start, auto_adjust=True, progress=False)[“Close”] 

    if isinstance(df, pd.Series): 

        df = df.to_frame(name=tickers[0]) 

    df = df.dropna(how=”all”).ffill().dropna() 

    return df 

 

 

def save_json(filename, payload): 

    path = DATA_DIR / filename 

    with open(path, “w”, encoding=”utf-8”) as f: 

        json.dump(payload, f, indent=2) 

    print(f”Wrote {path}”) 

 

 

def build_optimization(rets, now_iso): 

    mu = rets.mean().values * 252 

    cov = rets.cov().values * 252 

    n = len(EQUITIES) 

    rng = np.random.default_rng(42) 

 

    frontier = [] 

    best_sharpe = (-1e9, None) 

    min_vol = (1e9, None) 

 

    for _ in range(4000): 

        w = rng.random(n) 

        w /= w.sum() 

        p_ret = float(w @ mu) 

        p_vol = float(np.sqrt(w @ cov @ w)) 

        sharpe = p_ret / p_vol if p_vol > 0 else 0.0 

        if not (np.isfinite(p_ret) and np.isfinite(p_vol) and np.isfinite(sharpe)): 

            continue 

        point = { 

            “ret”: round(p_ret * 100, 2), 

            “vol”: round(p_vol * 100, 2), 

            “sharpe”: round(sharpe, 3), 

        } 

        if len(frontier) < 600: 

            frontier.append(point) 

        if sharpe > best_sharpe[0]: 

            best_sharpe = (sharpe, (w, point)) 

        if p_vol < min_vol[0]: 

            min_vol = (p_vol, (w, point)) 

 

    eq_w = np.full(n, 1.0 / n) 

    eq_ret = float(eq_w @ mu) 

    eq_vol = float(np.sqrt(eq_w @ cov @ eq_w)) 

    eq_sharpe = eq_ret / eq_vol if eq_vol > 0 else 0.0 

 

    def pack(label, w, ret_pct, vol_pct, sharpe_val): 

        return { 

            “label”: label, 

            “ret”: round(ret_pct, 2), 

            “vol”: round(vol_pct, 2), 

            “sharpe”: round(sharpe_val, 3), 

            “weights”: {t: round(float(wt) * 100, 1) for t, wt in zip(EQUITIES, w)}, 

        } 

 

    return { 

        “updated_at”: now_iso, 

        “tickers”: EQUITIES, 

        “frontier”: frontier, 

        “portfolios”: [ 

            pack(“Equal Weight”, eq_w, eq_ret * 100, eq_vol * 100, eq_sharpe), 

            pack(“Min Volatility”, min_vol[1][0], min_vol[1][1][“ret”], min_vol[1][1][“vol”], min_vol[1][1][“sharpe”]), 

             pack("Max Sharpe", best_sharpe[1][0], best_sharpe[1][1]["ret"], best_sharpe[1][1]["vol"], best_sharpe[1][1]["sharpe"]),


        ], 

    } 

 

 

def build_backtest(rets, now_iso): 

    eq_rets = rets.mean(axis=1) 

    roll_21 = (1 + eq_rets).rolling(21).apply(np.prod, raw=True) – 1 

    var_95 = eq_rets.rolling(252).quantile(0.05) * np.sqrt(21) 

    valid = pd.concat([roll_21, var_95], axis=1).dropna() 

    valid.columns = [“ret_21d”, “var_95_21d”] 

    breaches = valid[“ret_21d”] < valid[“var_95_21d”] 

 

    sample = valid.tail(250) 

    series = [ 

        { 

            “date”: idx.strftime(“%Y-%m-%d”), 

            “ret_21d”: round(float(row[“ret_21d”]) * 100, 2), 

            “var_95”: round(float(row[“var_95_21d”]) * 100, 2), 

            “breach”: bool(row[“ret_21d”] < row[“var_95_21d”]), 

        } 

        for idx, row in sample.iterrows() 

    ] 

 

    def replay_window(label, start_s, end_s): 

        sub = eq_rets.loc[start_s:end_s] 

        if sub.empty: 

            return None 

        cum = (1 + sub).cumprod() 

        dd = (cum / cum.cummax()) – 1 

        return { 

            “label”: label, 

            “start”: sub.index[0].strftime(“%Y-%m-%d”), 

            “end”: sub.index[-1].strftime(“%Y-%m-%d”), 

            “total_ret”: round(float(cum.iloc[-1] – 1) * 100, 2), 

            “max_dd”: round(float(dd.min()) * 100, 2), 

        } 

 

    replays = [ 

        r for r in [ 

            replay_window(“2020 COVID Shock”, “2020-02-19”, “2020-04-30”), 

            replay_window(“2022 Rate Shock”, “2022-01-03”, “2022-10-14”), 

        ] if r is not None 

    ] 

 

    return { 

        “updated_at”: now_iso, 

        “breach_rate_pct”: round(float(breaches.mean()) * 100, 2), 

        “total_breaches”: int(breaches.sum()), 

        “total_days”: int(len(valid)), 

        “series”: series, 

        “replays”: replays, 

    } 

 

 

def build_factors(rets, spy_rets, now_iso): 

    corr = rets.corr().round(3) 

    matrix = [[float(corr.loc[r, c]) for c in EQUITIES] for r in EQUITIES] 

 

    aligned = pd.concat([rets, spy_rets.rename(BENCHMARK)], axis=1).dropna() 

    bench_var = aligned[BENCHMARK].var() 

    betas = {} 

    for t in EQUITIES: 

        cov_t = aligned[t].cov(aligned[BENCHMARK]) 

        betas[t] = round(float(cov_t / bench_var), 3) if bench_var > 0 else 0.0 

 

    return { 

        “updated_at”: now_iso, 

        “tickers”: EQUITIES, 

        “corr_matrix”: matrix, 

        “benchmark”: BENCHMARK, 

        “betas”: betas, 

    } 

 

 

def build_cross_asset(eq_rets, now_iso): 

    tickers = list(CROSS_ASSETS.values()) 

    prices = fetch_close(tickers, start=”2020-01-01”) 

    ca_rets = prices.pct_change().dropna() 

    port_ret = eq_rets.mean(axis=1).rename(“Portfolio”) 

    merged = pd.concat([port_ret, ca_rets], axis=1).dropna() 

 

    summary = [] 

    for name, ticker in CROSS_ASSETS.items(): 

        if ticker not in merged.columns: 

            continue 

        s = merged[ticker] 

        ann_ret = float(s.mean() * 252 * 100) 

        ann_vol = float(s.std() * np.sqrt(252) * 100) 

        corr_eq = float(s.corr(merged[“Portfolio”])) 

        summary.append({ 

            “name”: name, 

            “ticker”: ticker, 

            “ann_ret”: round(ann_ret, 2), 

            “ann_vol”: round(ann_vol, 2), 

            “corr_to_portfolio”: round(corr_eq, 3), 

        }) 

 

    return { 

        “updated_at”: now_iso, 

        “assets”: summary, 

    } 

 

 

def main(): 

    now_iso = datetime.now(timezone.utc).strftime(“%Y-%m-%d %H:%M UTC”) 

    prices = fetch_close(EQUITIES + [BENCHMARK], start=”2019-01-01”) 

    bets = prices[EQUITIES].pct_change().dropna() 

    spy_rets = prices[BENCHMARK].pct_change().dropna() 

 

    save_json(“optimization.json”, build_optimization(rets, now_iso)) 

    save_json(“backtest.json”, build_backtest(rets, now_iso)) 

    save_json(“factors.json”, build_factors(rets, spy_rets, now_iso)) 

    save_json(“cross_asset.json”, build_cross_asset(rets, now_iso)) 

 

 

if __name__ == “__main__”: 

    main() 

 

 
