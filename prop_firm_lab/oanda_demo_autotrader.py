"""
1-Month Live Forward-Test Auto-Trader (OANDA Practice / Demo v20 API)
=====================================================================
Runs BOTH portfolios simultaneously with separate tags & risk sizing:
  [A] Big-TF 5-Engine Portfolio (Scaled by --scale, default 2.5x):
      1. XAU_8H_Regime   (Base 0.6% | SL 1.6*ATR | BE @ 1R -> TP 2.5R | MaxHold 18 bars)
      2. XAU_3H_Regime   (Base 0.4% | SL 1.6*ATR | BE @ 1R -> TP 2.5R | MaxHold 24 bars)
      3. XAU_6H_Donchian (Base 0.5% | SL 2.5*ATR | BE @ 1R -> TP 2.5R | MaxHold 18 bars)
      4. NAS_3H_Regime   (Base 0.5% | SL 2.0*ATR | BE @ 1R -> TP 2.5R | MaxHold 24 bars)
      5. NAS_8H_Donchian (Base 0.5% | SL 2.5*ATR | BE @ 1R -> TP 2.5R | MaxHold 18 bars)

  [B] 15m Walk-Forward RL Portfolio (Fixed Prop-Safe Risk):
      6. RL15M_XAU       (Fixed 0.50% | SL 1.5*ATR | BE @ 1R -> TP 2.5R | MaxHold 8h | 24/5)
      7. RL15M_NAS       (Fixed 0.45% | SL 1.5*ATR | BE @ 1R -> TP 2.5R | MaxHold 8h | 14-19 UTC)

  [C] 5m Walk-Forward RL & NY ORB Portfolio (Fixed Prop-Safe Risk):
      8. RL5M_NAS        (Fixed 0.30% | SL 3.0*ATR | BE @ 1R -> TP 2.5R | MaxHold 8h | 24/5)
      9. ORB5M_NAS       (Fixed 0.35% | SL 3.0*ATR | BE @ 1R -> TP 2.5R | MaxHold 8h | 14:00-16:30 UTC)
     10. ORB5M_XAU       (Fixed 0.35% | SL 3.0*ATR | BE @ 1R -> TP 2.5R | MaxHold 8h | 14:00-16:30 UTC)
"""

import argparse
import json
import os
import pickle
import time
import requests
import pandas as pd
import numpy as np

BASE_URL = "https://api-fxpractice.oanda.com/v3"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "results", "oanda_demo_state.json")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

ACCOUNTS = {
    "BIG_TF": "101-004-39173136-001",
    "RL15M":  "101-004-39173136-008",
    "RL5M":   "101-004-39173136-009",
    "ORB5M":  "101-004-39173136-010",
}


def build_tf_features(raw_mf: pd.DataFrame, tf_rule: str) -> pd.DataFrame:
    tf_hours = int(tf_rule.replace("h", ""))
    last_h1_close = raw_mf.index[-1] + pd.Timedelta(hours=1)
    df = raw_mf.resample(tf_rule).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    df = df[(df.index + pd.Timedelta(hours=tf_hours)) <= last_h1_close]

    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    df["atr50"] = tr.rolling(50).mean()

    df["ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()

    delta = df["Close"].diff()
    g2 = delta.clip(lower=0).rolling(2).mean()
    l2 = (-delta.clip(upper=0)).rolling(2).mean()
    df["rsi2"] = 100 - (100 / (1 + g2 / (l2 + 1e-9)))

    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    df["z20"] = (df["Close"] - sma20) / (std20 + 1e-9)

    up_m = df["High"].diff()
    dn_m = -df["Low"].diff()
    p_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    m_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    p_di = 100 * pd.Series(p_dm, index=df.index).rolling(14).mean() / (df["atr14"] + 1e-9)
    m_di = 100 * pd.Series(m_dm, index=df.index).rolling(14).mean() / (df["atr14"] + 1e-9)
    df["adx14"] = (100 * (p_di - m_di).abs() / (p_di + m_di + 1e-9)).rolling(14).mean()
    df["vol_sma20"] = df["Volume"].rolling(20).mean()
    return df.dropna()


def build_rl15m_features(raw_m15: pd.DataFrame, raw_h1: pd.DataFrame) -> pd.DataFrame:
    d = raw_m15.copy()
    eps = 1e-9

    hl = d["High"] - d["Low"]
    hc = (d["High"] - d["Close"].shift(1)).abs()
    lc = (d["Low"] - d["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["atr50"] = tr.rolling(50).mean()
    d["atr200"] = tr.rolling(200).mean()

    atr = d["atr14"] + eps
    rng = hl + eps

    d["body_ratio"] = (d["Close"] - d["Open"]) / rng
    d["upper_wick"] = (d["High"] - d[["Open", "Close"]].max(axis=1)) / rng
    d["lower_wick"] = (d[["Open", "Close"]].min(axis=1) - d["Low"]) / rng
    d["bar_range_atr"] = hl / atr
    d["vol_ratio"] = d["Volume"] / (d["Volume"].rolling(20).mean() + 1.0)

    for k in [1, 2, 4, 8, 16]:
        d[f"ret_{k}"] = (d["Close"] - d["Close"].shift(k)) / atr

    d["vol_comp_14_50"] = d["atr14"] / (d["atr50"] + eps)
    d["vol_comp_50_200"] = d["atr50"] / (d["atr200"] + eps)

    ema20 = d["Close"].ewm(span=20, adjust=False).mean()
    ema50 = d["Close"].ewm(span=50, adjust=False).mean()
    ema200 = d["Close"].ewm(span=200, adjust=False).mean()
    d["dist_ema20"] = (d["Close"] - ema20) / atr
    d["dist_ema50"] = (d["Close"] - ema50) / atr
    d["dist_ema200"] = (d["Close"] - ema200) / atr
    d["ema_slope_20"] = (ema20 - ema20.shift(4)) / atr

    sma20 = d["Close"].rolling(20).mean()
    std20 = d["Close"].rolling(20).std()
    d["z20"] = (d["Close"] - sma20) / (std20 + eps)

    delta = d["Close"].diff()
    for p in [2, 14]:
        g = delta.clip(lower=0).rolling(p).mean()
        l = (-delta.clip(upper=0)).rolling(p).mean()
        d[f"rsi{p}"] = (100 - (100 / (1 + g / (l + eps)))) / 100.0

    hh20 = d["High"].rolling(20).max()
    ll20 = d["Low"].rolling(20).min()
    d["donch_pos20"] = (d["Close"] - ll20) / (hh20 - ll20 + eps)

    tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
    vol = d["Volume"].clip(lower=1)
    day_key = d.index.date
    vwap = (tp * vol).groupby(day_key).cumsum() / vol.groupby(day_key).cumsum()
    d["dist_vwap"] = (d["Close"] - vwap) / atr
    d["vwap_slope"] = (vwap - vwap.shift(4)) / atr

    hrs = d.index.hour + d.index.minute / 60.0
    asia_mask = (hrs >= 0.0) & (hrs < 6.8)
    asia_h = d["High"].where(asia_mask).groupby(day_key).cummax().groupby(day_key).ffill()
    asia_l = d["Low"].where(asia_mask).groupby(day_key).cummin().groupby(day_key).ffill()
    d["dist_asia_h"] = (d["Close"] - asia_h) / atr
    d["dist_asia_l"] = (d["Close"] - asia_l) / atr
    d["sweep_asia_l"] = ((d["Low"] < asia_l) & (d["Close"] > asia_l)).astype(float)
    d["sweep_asia_h"] = ((d["High"] > asia_h) & (d["Close"] < asia_h)).astype(float)

    daily = raw_h1.resample("1D").agg({"High": "max", "Low": "min"}).dropna().shift(1)
    pdh = daily["High"].reindex(d.index, method="ffill")
    pdl = daily["Low"].reindex(d.index, method="ffill")
    d["dist_pdh"] = (d["Close"] - pdh) / atr
    d["dist_pdl"] = (d["Close"] - pdl) / atr
    d["sweep_pdl"] = ((d["Low"] < pdl) & (d["Close"] > pdl)).astype(float)
    d["sweep_pdh"] = ((d["High"] > pdh) & (d["Close"] < pdh)).astype(float)

    d["hr_sin"] = np.sin(2 * np.pi * hrs / 24.0)
    d["hr_cos"] = np.cos(2 * np.pi * hrs / 24.0)
    d["active_sess"] = ((hrs >= 7.0) & (hrs <= 19.5)).astype(int)

    last_h1_close = raw_h1.index[-1] + pd.Timedelta(hours=1)
    for tf_name, tf_rule in [("1h", "1h"), ("4h", "4h"), ("8h", "8h")]:
        tf_hrs = int(tf_rule.replace("h", ""))
        htf = raw_h1.resample(tf_rule).agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last"
        }).dropna()
        htf = htf[(htf.index + pd.Timedelta(hours=tf_hrs)) <= last_h1_close]
        htf_tr = pd.concat([
            htf["High"] - htf["Low"],
            (htf["High"] - htf["Close"].shift(1)).abs(),
            (htf["Low"] - htf["Close"].shift(1)).abs()
        ], axis=1).max(axis=1)
        htf_atr = htf_tr.rolling(14).mean() + eps
        htf_ema50 = htf["Close"].ewm(span=50, adjust=False).mean()
        htf_ema200 = htf["Close"].ewm(span=200, adjust=False).mean()
        feat_htf = pd.DataFrame({
            f"{tf_name}_ret": ((htf["Close"] - htf["Open"]) / htf_atr).values,
            f"{tf_name}_dist50": ((htf["Close"] - htf_ema50) / htf_atr).values,
            f"{tf_name}_dist200": ((htf["Close"] - htf_ema200) / htf_atr).values,
        }, index=htf.index + pd.Timedelta(hours=tf_hrs)).reindex(d.index, method="ffill")
        d = pd.concat([d, feat_htf], axis=1)

    return d.dropna()


class OandaClient:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        r = self._req("GET", f"{BASE_URL}/accounts", timeout=10)
        self.account_id = r.json()["accounts"][0]["id"]

    def _req(self, method: str, url: str, timeout: int = 15, **kwargs):
        last_err = None
        for attempt in range(3):
            try:
                r = self.s.request(method, url, timeout=timeout, **kwargs)
                r.raise_for_status()
                return r
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(2)
        raise last_err

    def get_balance(self, account_id: str) -> float:
        r = self._req("GET", f"{BASE_URL}/accounts/{account_id}/summary", timeout=10)
        return float(r.json()["account"]["balance"])

    def get_open_trades(self, account_id: str):
        r = self._req("GET", f"{BASE_URL}/accounts/{account_id}/openTrades", timeout=10)
        return r.json().get("trades", [])

    def get_candles(self, instrument: str, granularity="H1", count=4000) -> pd.DataFrame:
        r = self._req(
            "GET",
            f"{BASE_URL}/instruments/{instrument}/candles",
            params={"granularity": granularity, "count": count, "price": "M"},
            timeout=20,
        )
        rows = []
        for c in r.json().get("candles", []):
            if not c.get("complete", True):
                continue
            m = c["mid"]
            rows.append((c["time"], float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"]), int(c.get("volume", 0))))
        df = pd.DataFrame(rows, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
        df = df.set_index("Datetime").sort_index()
        return df[df.index.day_of_week < 5]

    def get_prices(self, account_id: str, instruments: str = "XAU_USD,NAS100_USD") -> dict:
        r = self._req("GET", f"{BASE_URL}/accounts/{account_id}/pricing", params={"instruments": instruments}, timeout=10)
        out = {}
        for p in r.json().get("prices", []):
            bid = float(p["bids"][0]["price"])
            ask = float(p["asks"][0]["price"])
            out[p["instrument"]] = {"bid": bid, "ask": ask, "mid": 0.5 * (bid + ask)}
        return out

    def place_order(self, account_id: str, instrument: str, units: int, sl_price: float, tp_price: float, tag: str):
        prec = 2 if instrument == "XAU_USD" else 1
        payload = {
            "order": {
                "type": "MARKET",
                "instrument": instrument,
                "units": str(units),
                "timeInForce": "FOK",
                "stopLossOnFill": {"price": f"{sl_price:.{prec}f}"},
                "takeProfitOnFill": {"price": f"{tp_price:.{prec}f}"},
                "clientExtensions": {"tag": tag},
                "tradeClientExtensions": {"tag": tag},
            }
        }
        r = self._req("POST", f"{BASE_URL}/accounts/{account_id}/orders", json=payload, timeout=10)
        return r.json()

    def move_sl(self, account_id: str, trade_id: str, instrument: str, new_sl: float):
        prec = 2 if instrument == "XAU_USD" else 1
        payload = {"stopLoss": {"price": f"{new_sl:.{prec}f}", "timeInForce": "GTC"}}
        self._req("PUT", f"{BASE_URL}/accounts/{account_id}/trades/{trade_id}/orders", json=payload, timeout=10)

    def close_trade(self, account_id: str, trade_id: str):
        self._req("PUT", f"{BASE_URL}/accounts/{account_id}/trades/{trade_id}/close", timeout=10)


def eval_big_tf_signals(raw_xau: pd.DataFrame, raw_nas: pd.DataFrame):
    sigs = []

    d = build_tf_features(raw_xau, "8h")
    r, prev = d.iloc[-1], d.iloc[-2]
    b = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 25) and (r["Close"] > r["Open"])) or \
        ((r["adx14"] < 25) and (prev["z20"] < -1.8) and (r["Close"] > r["Open"]))
    s = (r["adx14"] < 25) and (prev["z20"] > 1.8) and (r["Close"] < r["Open"])
    if b or s:
        sigs.append(("XAU_8H_Regime", "XAU_USD", 1 if b else -1, 1.6 * r["atr14"], 0.006, 18 * 8, str(d.index[-1]), True))

    d = build_tf_features(raw_xau, "3h")
    r, prev = d.iloc[-1], d.iloc[-2]
    b = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 25) and (r["Close"] > r["Open"])) or \
        ((r["adx14"] < 25) and (prev["z20"] < -1.5) and (r["Close"] > r["Open"]))
    s = (r["adx14"] < 25) and (prev["z20"] > 1.5) and (r["Close"] < r["Open"])
    if b or s:
        sigs.append(("XAU_3H_Regime", "XAU_USD", 1 if b else -1, 1.6 * r["atr14"], 0.004, 24 * 3, str(d.index[-1]), True))

    d = build_tf_features(raw_xau, "6h")
    rh = d["High"].shift(1).rolling(10).max().iloc[-1]
    rl = d["Low"].shift(1).rolling(10).min().iloc[-1]
    r = d.iloc[-1]
    b = (r["atr14"] > r["atr50"]) and (r["Close"] > rh) and (r["Close"] > r["Open"]) and (r["Close"] > r["ema50"]) and (r["Close"] > r["ema200"])
    s = (r["atr14"] > r["atr50"]) and (r["Close"] < rl) and (r["Close"] < r["Open"]) and (r["Close"] < r["ema50"]) and (r["Close"] < r["ema200"])
    if b or s:
        sigs.append(("XAU_6H_Donchian", "XAU_USD", 1 if b else -1, 2.5 * r["atr14"], 0.005, 18 * 6, str(d.index[-1]), True))

    d = build_tf_features(raw_nas, "3h")
    r, prev = d.iloc[-1], d.iloc[-2]
    b = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 15) and (r["Close"] > r["Open"])) or \
        ((r["adx14"] < 25) and (prev["z20"] < -1.8) and (r["Close"] > r["Open"]))
    s = (r["adx14"] < 25) and (prev["z20"] > 1.8) and (r["Close"] < r["Open"])
    if b or s:
        sigs.append(("NAS_3H_Regime", "NAS100_USD", 1 if b else -1, 2.0 * r["atr14"], 0.005, 24 * 3, str(d.index[-1]), True))

    d = build_tf_features(raw_nas, "8h")
    rh = d["High"].shift(1).rolling(10).max().iloc[-1]
    rl = d["Low"].shift(1).rolling(10).min().iloc[-1]
    r = d.iloc[-1]
    b = (r["atr14"] > r["atr50"]) and (r["Close"] > rh) and (r["Close"] > r["Open"]) and (r["Close"] > r["ema50"]) and (r["Close"] > r["ema200"])
    s = (r["atr14"] > r["atr50"]) and (r["Close"] < rl) and (r["Close"] < r["Open"]) and (r["Close"] < r["ema50"]) and (r["Close"] < r["ema200"])
    if b or s:
        sigs.append(("NAS_8H_Donchian", "NAS100_USD", 1 if b else -1, 2.5 * r["atr14"], 0.005, 18 * 8, str(d.index[-1]), True))

    return sigs


def eval_rl15m_signals(raw_xau_m15, raw_nas_m15, raw_xau_h1, raw_nas_h1):
    sigs = []
    configs = [
        ("RL15M_XAU", "XAU_USD", "rl15m_xau.pkl", 0.0050, raw_xau_m15, raw_xau_h1),
        ("RL15M_NAS", "NAS100_USD", "rl15m_nas.pkl", 0.0045, raw_nas_m15, raw_nas_h1),
    ]
    for tag, inst, pkl_name, risk_pct, m15_df, h1_df in configs:
        pkl_path = os.path.join(MODELS_DIR, pkl_name)
        if not os.path.exists(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            b = pickle.load(f)
        feat_df = build_rl15m_features(m15_df, h1_df)
        if len(feat_df) == 0:
            continue
        allowed_hrs = b.get("allowed_hours")
        if allowed_hrs is not None and int(feat_df.index[-1].hour) not in allowed_hrs:
            continue

        X_last = feat_df[b["feat_cols"]].iloc[[-1]].to_numpy(dtype=np.float32)
        X_sc = np.clip(b["scaler"].transform(X_last), -5, 5)
        if "mlp_long" in b:
            ql = (float(b["ridge_long"].predict(X_sc)[0]) + float(b["hgbr_long"].predict(X_last)[0]) + float(b["mlp_long"].predict(X_sc)[0])) / 3.0
            qs = (float(b["ridge_short"].predict(X_sc)[0]) + float(b["hgbr_short"].predict(X_last)[0]) + float(b["mlp_short"].predict(X_sc)[0])) / 3.0
        else:
            ql = 0.5 * float(b["ridge_long"].predict(X_sc)[0]) + 0.5 * float(b["hgbr_long"].predict(X_last)[0])
            qs = 0.5 * float(b["ridge_short"].predict(X_sc)[0]) + 0.5 * float(b["hgbr_short"].predict(X_last)[0])
        sl_d = b["sl_mult"] * float(feat_df["atr14"].iloc[-1])
        tau = b["tau"]

        print(f"  [{tag}] Q_L={ql:+.3f} | Q_S={qs:+.3f} (tau={tau:.2f}) | Bar={feat_df.index[-1]}")
        if sl_d < b["min_sl"]:
            continue
        if ql > tau and ql > qs:
            sigs.append((tag, inst, 1, sl_d, risk_pct, b["max_hours"], str(feat_df.index[-1]), False))
        elif qs > tau and qs > ql:
            sigs.append((tag, inst, -1, sl_d, risk_pct, b["max_hours"], str(feat_df.index[-1]), False))
    return sigs


def eval_5m_signals(raw_xau_m5, raw_nas_m5, raw_xau_h1, raw_nas_h1):
    sigs = []
    for inst, pkl_name, m5_df, h1_df, do_rl3, rl3_tag, rl3_tau, rl3_rp, orb_tag, orb_tau, orb_rp in [
        ("NAS100_USD", "rl5m_nas.pkl", raw_nas_m5, raw_nas_h1, True, "RL5M_NAS", 0.18, 0.0030, "ORB5M_NAS", 0.05, 0.0035),
        ("XAU_USD", "rl5m_xau.pkl", raw_xau_m5, raw_xau_h1, False, "", 0.18, 0.0, "ORB5M_XAU", 0.10, 0.0035),
    ]:
        pkl_path = os.path.join(MODELS_DIR, pkl_name)
        if not os.path.exists(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            b = pickle.load(f)
        feat_df = build_rl15m_features(m5_df, h1_df)
        if len(feat_df) == 0:
            continue

        X_last = feat_df[b["feat_cols"]].iloc[[-1]].to_numpy(dtype=np.float32)
        X_sc = np.clip(b["scaler"].transform(X_last), -5, 5)
        ql = (float(b["ridge_long"].predict(X_sc)[0]) + float(b["hgbr_long"].predict(X_last)[0]) + float(b["mlp_long"].predict(X_sc)[0])) / 3.0
        qs = (float(b["ridge_short"].predict(X_sc)[0]) + float(b["hgbr_short"].predict(X_last)[0]) + float(b["mlp_short"].predict(X_sc)[0])) / 3.0
        sl_d = b["sl_mult"] * float(feat_df["atr14"].iloc[-1])
        bar_ts = str(feat_df.index[-1])
        print(f"  [5M_{inst}] Q_L={ql:+.3f} | Q_S={qs:+.3f} | Bar={bar_ts}")

        if sl_d < b["min_sl"]:
            continue

        # 1. RL5M (24/5)
        if do_rl3:
            if ql > rl3_tau and ql > qs:
                sigs.append((rl3_tag, inst, 1, sl_d, rl3_rp, b["max_hours"], bar_ts, False))
            elif qs > rl3_tau and qs > ql:
                sigs.append((rl3_tag, inst, -1, sl_d, rl3_rp, b["max_hours"], bar_ts, False))

        # 2. NY ORB 13:30-14:00 UTC -> 14:00-16:30 UTC
        last_ts = feat_df.index[-1]
        hr_dec = last_ts.hour + last_ts.minute / 60.0
        if 14.0 <= hr_dec <= 16.5:
            today_df = feat_df[feat_df.index.date == last_ts.date()]
            or_df = today_df[(today_df.index.hour + today_df.index.minute / 60.0 >= 13.5) & (today_df.index.hour + today_df.index.minute / 60.0 < 14.0)]
            if len(or_df) > 0:
                orb_h = float(or_df["High"].max())
                orb_l = float(or_df["Low"].min())
                last_r = feat_df.iloc[-1]
                if last_r["Close"] > orb_h and last_r["body_ratio"] > 0.25 and last_r["4h_dist200"] > 0 and ql > orb_tau:
                    sigs.append((orb_tag, inst, 1, sl_d, orb_rp, b["max_hours"], bar_ts, False))
                elif last_r["Close"] < orb_l and last_r["body_ratio"] < -0.25 and last_r["4h_dist200"] < 0 and qs > orb_tau:
                    sigs.append((orb_tag, inst, -1, sl_d, orb_rp, b["max_hours"], bar_ts, False))
    return sigs


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"last_bar": {}, "trades": {}}


def save_state(st):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=2)
    os.replace(tmp, STATE_FILE)


def run_cycle(client: OandaClient, scale: float, dry_run: bool):
    bals = {k: client.get_balance(aid) for k, aid in ACCOUNTS.items()}
    trades_by_acc = {k: client.get_open_trades(aid) for k, aid in ACCOUNTS.items()}
    prices = client.get_prices(ACCOUNTS["BIG_TF"], "XAU_USD,NAS100_USD")
    raw_xau_h1 = client.get_candles("XAU_USD", "H1", 4000)
    raw_nas_h1 = client.get_candles("NAS100_USD", "H1", 4000)
    raw_xau_m15 = client.get_candles("XAU_USD", "M15", 1500)
    raw_nas_m15 = client.get_candles("NAS100_USD", "M15", 1500)
    raw_xau_m5 = client.get_candles("XAU_USD", "M5", 1500)
    raw_nas_m5 = client.get_candles("NAS100_USD", "M5", 1500)
    state = load_state()

    all_open = [tr for lst in trades_by_acc.values() for tr in lst]
    open_ids = {tr["id"] for tr in all_open}
    state["trades"] = {tid: meta for tid, meta in state.get("trades", {}).items() if tid in open_ids}

    bal_str = " | ".join([f"{k}: ${bals[k]:,.2f} ({len(trades_by_acc[k])} open)" for k in ACCOUNTS])
    print(f"[{pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}] {bal_str}")
    print(f"  Live Mid -> XAU_USD: ${prices['XAU_USD']['mid']:.2f} | NAS100_USD: {prices['NAS100_USD']['mid']:.1f}")

    open_by_tag = {}
    for acc_key, aid in ACCOUNTS.items():
        for tr in trades_by_acc[acc_key]:
            tag = tr.get("clientExtensions", {}).get("tag", "")
            open_by_tag[tag] = tr
            meta = state["trades"].get(tr["id"])
            if not meta:
                continue
            inst = tr["instrument"]
            entry = float(tr["price"])
            sl_d = meta["sl_dist"]
            side = 1 if float(tr["currentUnits"]) > 0 else -1
            px = prices[inst]["bid"] if side == 1 else prices[inst]["ask"]
            r_now = ((px - entry) / sl_d) if side == 1 else ((entry - px) / sl_d)
            age_hrs = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(tr["openTime"])).total_seconds() / 3600.0

            if not meta.get("be_moved") and r_now >= 1.0:
                new_sl = entry + 0.05 * sl_d if side == 1 else entry - 0.05 * sl_d
                print(f"  -> [{acc_key}] Moving {tag} ({tr['id']}) SL to Breakeven (+0.05R = {new_sl:.2f})")
                if not dry_run:
                    client.move_sl(aid, tr["id"], inst, new_sl)
                    meta["be_moved"] = True
            elif age_hrs >= meta["max_hours"]:
                print(f"  -> [{acc_key}] MaxHold reached for {tag} ({tr['id']}), closing trade.")
                if not dry_run:
                    client.close_trade(aid, tr["id"])

    sigs = (
        eval_big_tf_signals(raw_xau_h1, raw_nas_h1)
        + eval_rl15m_signals(raw_xau_m15, raw_nas_m15, raw_xau_h1, raw_nas_h1)
        + eval_5m_signals(raw_xau_m5, raw_nas_m5, raw_xau_h1, raw_nas_h1)
    )
    if not sigs:
        print("  No new engine signals on latest closed bars.")
    for tag, inst, side, sl_d, base_rp, max_hours, bar_ts, use_scale in sigs:
        if tag in open_by_tag or state["last_bar"].get(tag) == bar_ts:
            continue
        acc_key = "RL15M" if tag.startswith("RL15M_") else ("ORB5M" if tag == "ORB5M_NAS" else ("RL5M" if tag.startswith(("RL5M_", "ORB5M_")) else "BIG_TF"))
        aid = ACCOUNTS[acc_key]
        acc_trades = trades_by_acc[acc_key]
        opp_open = any((tr["instrument"] == inst) and ((1 if float(tr["currentUnits"]) > 0 else -1) != side) for tr in acc_trades)
        if opp_open:
            print(f"  SKIP [{tag}] opposite direction already open on {acc_key}/{inst}")
            state["last_bar"][tag] = bar_ts
            continue
        px = prices[inst]["ask"] if side == 1 else prices[inst]["bid"]
        eff_scale = scale if use_scale else 1.0
        risk_usd = bals[acc_key] * base_rp * eff_scale
        units = max(1, int(round(risk_usd / sl_d))) * side
        sl_px = px - sl_d if side == 1 else px + sl_d
        tp_px = px + 2.5 * sl_d if side == 1 else px - 2.5 * sl_d

        print(f"  SIGNAL [{acc_key}:{tag}] {inst} {'BUY' if side==1 else 'SELL'} {abs(units)} units @ ~{px:.2f} | SL={sl_px:.2f} | TP={tp_px:.2f} | Risk=${risk_usd:.2f}")
        if not dry_run:
            res = client.place_order(aid, inst, units, sl_px, tp_px, tag)
            tid = res.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
            if tid:
                state["trades"][tid] = {"sl_dist": sl_d, "max_hours": max_hours, "be_moved": False}
                acc_trades.append({"id": tid, "instrument": inst, "currentUnits": str(units)})
            state["last_bar"][tag] = bar_ts

    if not dry_run:
        save_state(state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=float, default=2.5, help="Big-TF Risk scale (1.0=Base, 2.5=Funded, 3.5=Challenge)")
    p.add_argument("--once", action="store_true", help="Run one check and exit")
    p.add_argument("--dry-run", action="store_true", help="Do not send live orders")
    args = p.parse_args()

    token = os.environ.get("OANDA_API_KEY", "").strip()
    if not token:
        raise RuntimeError("Set OANDA_API_KEY environment variable first.")
    client = OandaClient(token)

    if args.once:
        run_cycle(client, args.scale, args.dry_run)
        return

    print(f"Starting 24/5 OANDA Demo Auto-Trader (BigTF Scale={args.scale}x, RL15M=0.50%/0.35%, DryRun={args.dry_run})...")
    while True:
        try:
            run_cycle(client, args.scale, args.dry_run)
        except Exception as e:
            print(f"Cycle error: {e}")
        time.sleep(300)


if __name__ == "__main__":
    main()
