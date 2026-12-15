"""
Grid Metric & Periodic Execution Worker
=====================================
Runs scheduled multi-timeframe evaluations across configured endpoints.
"""
import argparse
import json
import os
import pickle
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://api-fxpractice.oanda.com/v3"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "results", "worker_state.json")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models") if os.path.exists(os.path.join(SCRIPT_DIR, "models")) else os.path.join(SCRIPT_DIR, "data")
NY_TZ = ZoneInfo("America/New_York")


def _load_accounts() -> dict:
    raw_env = os.environ.get("OANDA_ACCOUNTS_JSON", "").strip()
    if raw_env:
        return json.loads(raw_env)
    loc_p = os.path.join(SCRIPT_DIR, "local_accounts.json")
    if os.path.exists(loc_p):
        with open(loc_p, "r") as f:
            return json.load(f)
    raise RuntimeError("Set OANDA_ACCOUNTS_JSON or create local_accounts.json")


ACCOUNTS = _load_accounts()

INST_META = {
    "NAS100_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
    "DE30_EUR":   {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "EUR"},
    "XAU_USD":    {"px_prec": 2, "units_prec": 1, "min_units": 0.10, "quote": "USD"},
}

ENG_SPECS = {
    "NAS15M_U4_Q4":     {"acc": "T1_PORTFOLIO", "inst": "NAS100_USD", "risk": 0.005, "tp_mult": 3.0, "max_hours": 6.0,   "flat_et": True},
    "DE30_4H_SYMMR":    {"acc": "T1_PORTFOLIO", "inst": "DE30_EUR",   "risk": 0.005, "tp_mult": 2.5, "max_hours": 80.0,  "flat_et": False},
    "XAU_8H_REGIME":    {"acc": "T1_PORTFOLIO", "inst": "XAU_USD",    "risk": 0.005, "tp_mult": 2.5, "max_hours": 144.0, "flat_et": False},
    "NAS10M_U4_Q4":     {"acc": "NAS10M_HF",    "inst": "NAS100_USD", "risk": 0.005, "tp_mult": 3.0, "max_hours": 4.0,   "flat_et": True},
    "NAS30M_U4_PURG":   {"acc": "NAS30M_PURG",  "inst": "NAS100_USD", "risk": 0.005, "tp_mult": 3.0, "max_hours": 7.0,   "flat_et": True},
    "NAS15M_VWAP_BASE": {"acc": "NAS15M_VWAP",  "inst": "NAS100_USD", "risk": 0.005, "tp_mult": 3.0, "max_hours": 6.0,   "flat_et": True},
}


# ---------------------------------------------------------------------------
# Strictly Causal Higher-TF Features (DE30 4H SymMR & XAU 8H Regime)
# ---------------------------------------------------------------------------
def build_htf_features(raw_h1: pd.DataFrame, tf_rule: str) -> pd.DataFrame:
    tf_hours = int(tf_rule.replace("h", ""))
    last_h1_close = raw_h1.index[-1] + pd.Timedelta(hours=1)
    df = raw_h1.resample(tf_rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    df = df[(df.index + pd.Timedelta(hours=tf_hours)) <= last_h1_close].copy()

    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()

    delta = df["Close"].diff()
    g2 = delta.clip(lower=0).rolling(2).mean()
    l2 = (-delta.clip(upper=0)).rolling(2).mean()
    df["rsi2"] = 100.0 - (100.0 / (1.0 + g2 / (l2 + 1e-9)))

    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    df["z20"] = (df["Close"] - sma20) / (std20 + 1e-9)

    up_m = df["High"].diff()
    dn_m = -df["Low"].diff()
    p_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    m_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    p_di = 100.0 * pd.Series(p_dm, index=df.index).rolling(14).mean() / (df["atr14"] + 1e-9)
    m_di = 100.0 * pd.Series(m_dm, index=df.index).rolling(14).mean() / (df["atr14"] + 1e-9)
    df["adx14"] = (100.0 * (p_di - m_di).abs() / (p_di + m_di + 1e-9)).rolling(14).mean()
    return df.dropna()


def eval_htf_signals(raw_de_h1: pd.DataFrame, raw_xau_h1: pd.DataFrame):
    sigs = []
    # 1. DE30_4H_SymMR (SL 2.0*ATR, TP 2.5R, BE@1R->+0.05R, Max 20*4h=80h)
    d_de = build_htf_features(raw_de_h1, "4h")
    if len(d_de) >= 5:
        r, prev = d_de.iloc[-1], d_de.iloc[-2]
        bl = (r["adx14"] < 25.0) and (prev["z20"] < -1.8) and (r["Close"] > r["Open"])
        bs = (r["adx14"] < 25.0) and (prev["z20"] > 1.8) and (r["Close"] < r["Open"])
        sl_d = 2.0 * float(r["atr14"])
        if (bl ^ bs) and sl_d >= 0.0003 * float(r["Close"]):
            sigs.append(("DE30_4H_SYMMR", 1 if bl else -1, sl_d, str(d_de.index[-1]), "4h"))

    # 2. XAU_8H_Regime (SL 1.6*ATR, TP 2.5R, BE@1R->+0.05R, Max 18*8h=144h)
    d_x = build_htf_features(raw_xau_h1, "8h")
    if len(d_x) >= 5:
        r, prev = d_x.iloc[-1], d_x.iloc[-2]
        bl = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 20.0) and (r["Close"] > r["Open"])) or (
            (r["adx14"] < 25.0) and (prev["z20"] < -1.8) and (r["Close"] > r["Open"])
        )
        bs = (r["adx14"] < 25.0) and (prev["z20"] > 1.8) and (r["Close"] < r["Open"])
        sl_d = 1.6 * float(r["atr14"])
        if (bl ^ bs) and sl_d >= 0.0003 * float(r["Close"]):
            sigs.append(("XAU_8H_REGIME", 1 if bl else -1, sl_d, str(d_x.index[-1]), "8h"))

    return sigs


# ---------------------------------------------------------------------------
# Strictly Causal Intraday Features (10m / 15m / 30m Parity w/ Backtests)
# ---------------------------------------------------------------------------
def build_mtf_base_live(raw_m5: pd.DataFrame, raw_h1: pd.DataFrame, tf_rule: str, drop_cols: bool = False):
    tf_mins = int(tf_rule.replace("min", ""))
    last_m5_close = raw_m5.index[-1] + pd.Timedelta(minutes=5)
    df = raw_m5.resample(tf_rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    df = df[(df.index + pd.Timedelta(minutes=tf_mins)) <= last_m5_close].copy()

    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    df["atr50"] = tr.rolling(50).mean()
    atr = df["atr14"] + 1e-9

    df["vol_ratio"] = df["atr14"] / (df["atr50"] + 1e-9)
    df["vol_pct"] = df["atr14"] / (df["Close"] + 1e-9)
    df["body_ratio"] = (df["Close"] - df["Open"]) / (hl + 1e-9)
    df["up_wick"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / (hl + 1e-9)
    df["dn_wick"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / (hl + 1e-9)

    for k in (1, 2, 4, 8, 16):
        df[f"ret_{k}"] = (df["Close"] - df["Close"].shift(k)) / atr
    for span in (10, 20, 50, 200):
        ema = df["Close"].ewm(span=span, adjust=False).mean()
        df[f"dist_ema{span}"] = (df["Close"] - ema) / atr

    delta = df["Close"].diff()
    g2 = delta.clip(lower=0).rolling(2).mean()
    l2 = (-delta.clip(upper=0)).rolling(2).mean()
    df["rsi2"] = 100.0 - (100.0 / (1.0 + g2 / (l2 + 1e-9)))
    g14 = delta.clip(lower=0).rolling(14).mean()
    l14 = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi14"] = 100.0 - (100.0 / (1.0 + g14 / (l14 + 1e-9)))

    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    df["z20"] = (df["Close"] - sma20) / (std20 + 1e-9)

    # Higher-TF causal 4h and 1d from completed H1 bars (no future bar bleed, zero double-shift)
    last_h1_close = raw_h1.index[-1] + pd.Timedelta(hours=1)
    h4 = raw_h1.resample("4h", label="left", closed="left").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    h4["h4_d50_m"] = (h4["Close"] - h4["Close"].ewm(span=50, adjust=False).mean()) / (h4["Close"] + 1e-9)
    h4["h4_d200_m"] = (h4["Close"] - h4["Close"].ewm(span=200, adjust=False).mean()) / (h4["Close"] + 1e-9)
    h4_comp = h4[(h4.index + pd.Timedelta(hours=4)) <= last_h1_close]
    df["h4_d50"] = pd.Series(h4_comp["h4_d50_m"].to_numpy(), index=h4_comp.index + pd.Timedelta(hours=4)).reindex(df.index, method="ffill")
    df["h4_d200"] = pd.Series(h4_comp["h4_d200_m"].to_numpy(), index=h4_comp.index + pd.Timedelta(hours=4)).reindex(df.index, method="ffill")

    d1 = raw_h1.resample("1d", label="left", closed="left").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    d1["d1_ret1"] = d1["Close"].pct_change(1)
    d1["d1_rng"] = (d1["High"] - d1["Low"]) / (d1["Close"] + 1e-9)
    d1_comp = d1[(d1.index + pd.Timedelta(days=1)) <= last_h1_close]
    df["d1_ret1"] = pd.Series(d1_comp["d1_ret1"].to_numpy(), index=d1_comp.index + pd.Timedelta(days=1)).reindex(df.index, method="ffill")
    df["d1_rng"] = pd.Series(d1_comp["d1_rng"].to_numpy(), index=d1_comp.index + pd.Timedelta(days=1)).reindex(df.index, method="ffill")

    hrs_utc = df.index.hour + df.index.minute / 60.0
    df["hr_sin"] = np.sin(2.0 * np.pi * hrs_utc / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * hrs_utc / 24.0)
    df["dow"] = df.index.dayofweek / 4.0

    if not drop_cols:
        return df.dropna()
    return df


def build_nas_intraday_features(raw_nas_m5, raw_spx_m5, raw_us30_m5, raw_xau_m5, raw_nas_h1, tf_rule: str, live_spread: float):
    df = build_mtf_base_live(raw_nas_m5, raw_nas_h1, tf_rule)
    loc = df.index.tz_convert(NY_TZ)
    hrs = loc.hour + loc.minute / 60.0
    dk = loc.date
    liq_mask = (hrs >= 10.0) & (hrs <= 15.5)

    # Strictly causal session VWAP
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].clip(lower=1.0)
    pv = (tp * vol).where(liq_mask, 0.0)
    vv = vol.where(liq_mask, 0.0)
    cum_pv = pv.groupby(dk).cumsum()
    cum_v = vv.groupby(dk).cumsum()
    vwap = np.where(cum_v > 0, cum_pv / cum_v, df["Close"])
    df["dist_vwap"] = (df["Close"] - vwap) / (df["atr14"] + 1e-9)

    # Causal completed 1H trend & 4H/D1 from H1 history (available as soon as bar closes!)
    last_h1_close = raw_nas_h1.index[-1] + pd.Timedelta(hours=1)
    h1 = raw_nas_h1[(raw_nas_h1.index + pd.Timedelta(hours=1)) <= last_h1_close].copy()
    h1_ema20 = h1["Close"].ewm(span=20, adjust=False).mean()
    h1_ema50 = h1["Close"].ewm(span=50, adjust=False).mean()
    h1_tr = np.maximum(
        h1["High"] - h1["Low"],
        np.maximum((h1["High"] - h1["Close"].shift(1)).abs(), (h1["Low"] - h1["Close"].shift(1)).abs()),
    )
    h1_atr = h1_tr.rolling(14).mean()
    df["h1_d20"] = pd.Series(((h1["Close"] - h1_ema20) / (h1_atr + 1e-9)).to_numpy(), index=h1.index + pd.Timedelta(hours=1)).reindex(df.index, method="ffill").fillna(0.0)
    df["h1_slope"] = pd.Series(((h1_ema20 - h1_ema50) / (h1_atr + 1e-9)).to_numpy(), index=h1.index + pd.Timedelta(hours=1)).reindex(df.index, method="ffill").fillna(0.0)

    h4 = raw_nas_h1.resample("4h", label="left", closed="left").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    h4 = h4[(h4.index + pd.Timedelta(hours=4)) <= last_h1_close].copy()
    h4_d50_v = h4["Close"] - h4["Close"].ewm(span=50, adjust=False).mean()
    df["h4_d50"] = pd.Series(h4_d50_v.to_numpy(), index=h4.index + pd.Timedelta(hours=4)).reindex(df.index, method="ffill").fillna(0.0)

    d1 = raw_nas_h1.resample("1d", label="left", closed="left").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    d1 = d1[(d1.index + pd.Timedelta(days=1)) <= last_h1_close].copy()
    d1_d20_v = d1["Close"] - d1["Close"].ewm(span=20, adjust=False).mean()
    df["d1_d20"] = pd.Series(d1_d20_v.to_numpy(), index=d1.index + pd.Timedelta(days=1)).reindex(df.index, method="ffill").fillna(0.0)

    # Intermarket causal peers at same tf_rule
    tf_mins = int(tf_rule.replace("min", ""))
    for pname, raw_p in [("spx", raw_spx_m5), ("us30", raw_us30_m5), ("xau", raw_xau_m5)]:
        last_p_close = raw_p.index[-1] + pd.Timedelta(minutes=5)
        sub = raw_p.resample(tf_rule, label="left", closed="left").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        sub = sub[(sub.index + pd.Timedelta(minutes=tf_mins)) <= last_p_close].copy()
        shl = sub["High"] - sub["Low"]
        shc = (sub["High"] - sub["Close"].shift(1)).abs()
        slc = (sub["Low"] - sub["Close"].shift(1)).abs()
        satr = pd.concat([shl, shc, slc], axis=1).max(axis=1).rolling(14).mean() + 1e-9
        sema20 = sub["Close"].ewm(span=20, adjust=False).mean()
        sub["d20"] = (sub["Close"] - sema20) / satr
        sub["ret4"] = (sub["Close"] - sub["Close"].shift(4)) / satr
        sub = sub.reindex(df.index, method="ffill")
        df[f"{pname}_d20"] = sub["d20"].fillna(0.0)
        df[f"{pname}_ret4"] = sub["ret4"].fillna(0.0)

    df["nas_ret4"] = ((df["Close"] - df["Close"].shift(4)) / (df["atr14"] + 1e-9)).fillna(0.0)
    df["tgt_ret4"] = df["nas_ret4"]
    df["rel_spx"] = df["nas_ret4"] - df["spx_ret4"]
    df["rel_us30"] = df["nas_ret4"] - df["us30_ret4"]
    df["rel_xau"] = df["nas_ret4"] - df["xau_ret4"]

    # Local NY clock sin/cos & volatility/microstructure features (used by 10m/15m & 30m Purged)
    df["hr_sin"] = np.sin(2.0 * np.pi * hrs / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * hrs / 24.0)
    df["loc_hr_sin"] = df["hr_sin"]
    df["loc_hr_cos"] = df["hr_cos"]
    df["atr_rank"] = df["atr14"].rolling(96).rank(pct=True).fillna(0.5)
    df["sp_atr"] = float(live_spread) / (df["atr14"].to_numpy() + 1e-9)

    c_s = df["Close"]
    r1 = c_s.pct_change(1)
    for w in (10, 20):
        net = (c_s - c_s.shift(w)).abs()
        tot = c_s.diff().abs().rolling(w).sum() + 1e-9
        df[f"er_{w}"] = (net / tot).fillna(0.5)
    v1 = r1.rolling(48).var() + 1e-12
    v4 = c_s.pct_change(4).rolling(48).var()
    df["vr_4"] = (v4 / (4.0 * v1)).clip(0.1, 3.0).fillna(1.0)
    df["skew_24"] = r1.rolling(24).skew().clip(-3.0, 3.0).fillna(0.0)
    df["atr_rank_240"] = df["atr14"].rolling(240).rank(pct=True).fillna(0.5)
    hi16, lo16 = df["High"].rolling(16).max(), df["Low"].rolling(16).min()
    df["chan_pos16"] = ((c_s - lo16) / (hi16 - lo16 + 1e-9)).fillna(0.5)

    # U4 Playbook triggers
    ny_all = (hrs >= 9.5) & (hrs <= 15.75)
    lon_mask = (hrs >= 3.0) & (hrs < 9.5)
    lon_hi = df["High"].where(lon_mask).groupby(dk).transform("max").to_numpy()
    lon_lo = df["Low"].where(lon_mask).groupby(dk).transform("min").to_numpy()

    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    body = np.abs(c - o) / np.maximum(h - l, 1e-9)
    t_em, h1d = df["dist_ema20"].to_numpy(), df["h1_d20"].to_numpy()
    d_vwap = df["dist_vwap"].to_numpy()
    d_vwap_prev = pd.Series(d_vwap).shift(1).to_numpy()
    hp, lp, cp = df["High"].shift(1).to_numpy(), df["Low"].shift(1).to_numpy(), df["Close"].shift(1).to_numpy()

    vw_l = liq_mask & (t_em > 0) & (d_vwap_prev <= 0.15) & (d_vwap > 0.05) & (c > o) & (body > 0.25)
    vw_s = liq_mask & (t_em < 0) & (d_vwap_prev >= -0.15) & (d_vwap < -0.05) & (c < o) & (body > 0.25)
    fvg_l = ny_all & (h1d > 0) & (lp > df["High"].shift(3).to_numpy()) & (l <= hp) & (c > o) & (body > 0.30)
    fvg_s = ny_all & (h1d < 0) & (hp < df["Low"].shift(3).to_numpy()) & (h >= lp) & (c < o) & (body > 0.30)
    lbo_l = ny_all & (h1d > 0) & (c > lon_hi) & (cp <= lon_hi) & (body > 0.35)
    lbo_s = ny_all & (h1d < 0) & (c < lon_lo) & (cp >= lon_lo) & (body > 0.35)
    ib_p = (pd.Series(h).shift(1) <= pd.Series(h).shift(2)).to_numpy() & (pd.Series(l).shift(1) >= pd.Series(l).shift(2)).to_numpy()
    ibo_l = ny_all & (h1d > 0) & ib_p & (c > hp) & (c > o) & (body > 0.35)
    ibo_s = ny_all & (h1d < 0) & ib_p & (c < lp) & (c < o) & (body > 0.35)

    u4_l = vw_l | fvg_l | lbo_l | ibo_l
    u4_s = vw_s | fvg_s | lbo_s | ibo_s
    side_u4 = np.where(u4_l & ~u4_s, 1, np.where(u4_s & ~u4_l, -1, 0))
    side_vw = np.where(vw_l & ~vw_s, 1, np.where(vw_s & ~vw_l, -1, 0))

    df["is_vw"] = (vw_l | vw_s).astype(float)
    df["is_fvg"] = (fvg_l | fvg_s).astype(float)
    df["is_lbo"] = (lbo_l | lbo_s).astype(float)
    df["is_ibo"] = (ibo_l | ibo_s).astype(float)
    return df, side_u4, side_vw


def score_bundle_last_bar(bundle: dict, df_feat: pd.DataFrame, side_arr: np.ndarray):
    s = int(side_arr[-1])
    if s == 0 or len(df_feat) == 0:
        return None
    row = df_feat.iloc[[-1]].copy()
    for col in bundle["dir_cols"]:
        if col in row.columns:
            row[f"dir_{col}"] = row[col].to_numpy() * s
    X_raw = np.nan_to_num(row[bundle["all_cols"]].to_numpy(dtype=np.float32), 0.0)
    X_sc = np.clip(bundle["scaler"].transform(X_raw), -4.0, 4.0)

    if bundle["kind"] == "reg_q4":
        p_mlp = sum(float(m.predict(X_sc)[0]) for m in bundle["mlps"]) / len(bundle["mlps"])
        score = (
            0.50 * p_mlp
            + 0.20 * float(bundle["ridge"].predict(X_sc)[0])
            + 0.15 * float(bundle["huber"].predict(X_sc)[0])
            + 0.15 * float(bundle["hgb"].predict(X_sc)[0])
        )
    else:  # purged_meta (30m)
        score = 0.45 * float(bundle["ridge"].predict(X_sc)[0]) + 0.55 * float(bundle["hgb"].predict(X_sc)[0])

    sl_d = float(bundle["sl_mult"]) * float(df_feat["atr14"].iloc[-1])
    close_px = float(df_feat["Close"].iloc[-1])
    bar_ts = str(df_feat.index[-1])
    passed = (score >= float(bundle["thresh"])) and (sl_d >= 0.0003 * close_px)
    print(f"  [{bundle['tag']}] side={s:+d} score={score:+.4f} thresh={bundle['thresh']:+.4f} pass={passed} | Bar={bar_ts}")
    if not passed:
        return None
    return (bundle["tag"], s, sl_d, bar_ts, bundle["tf"])


# ---------------------------------------------------------------------------
# OANDA v20 API Client
# ---------------------------------------------------------------------------
class OandaClient:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})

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

    def get_summary(self, account_id: str) -> dict:
        return self._req("GET", f"{BASE_URL}/accounts/{account_id}/summary", timeout=10).json()["account"]

    def get_open_trades(self, account_id: str):
        return self._req("GET", f"{BASE_URL}/accounts/{account_id}/openTrades", timeout=10).json().get("trades", [])

    def get_candles(self, instrument: str, granularity: str, count: int) -> pd.DataFrame:
        r = self._req(
            "GET",
            f"{BASE_URL}/instruments/{instrument}/candles",
            params={"granularity": granularity, "count": count, "price": "M"},
            timeout=25,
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
        df = df[~df.index.duplicated(keep="first")]
        return df[df.index.day_of_week < 5]

    def get_prices(self, account_id: str, instruments: str) -> dict:
        r = self._req("GET", f"{BASE_URL}/accounts/{account_id}/pricing", params={"instruments": instruments}, timeout=10)
        out = {}
        for p in r.json().get("prices", []):
            bid = float(p["bids"][0]["price"])
            ask = float(p["asks"][0]["price"])
            out[p["instrument"]] = {"bid": bid, "ask": ask, "mid": 0.5 * (bid + ask), "spread": ask - bid}
        return out

    def place_order(self, account_id: str, instrument: str, units: float, sl_price: float, tp_price: float, tag: str):
        meta = INST_META[instrument]
        px_prec, u_prec = meta["px_prec"], meta["units_prec"]
        u_str = f"{units:.{u_prec}f}"
        payload = {
            "order": {
                "type": "MARKET",
                "instrument": instrument,
                "units": u_str,
                "timeInForce": "FOK",
                "stopLossOnFill": {"price": f"{sl_price:.{px_prec}f}"},
                "takeProfitOnFill": {"price": f"{tp_price:.{px_prec}f}"},
                "clientExtensions": {"tag": tag},
                "tradeClientExtensions": {"tag": tag},
            }
        }
        return self._req("POST", f"{BASE_URL}/accounts/{account_id}/orders", json=payload, timeout=10).json()

    def move_sl(self, account_id: str, trade_id: str, instrument: str, new_sl: float):
        px_prec = INST_META[instrument]["px_prec"]
        payload = {"stopLoss": {"price": f"{new_sl:.{px_prec}f}", "timeInForce": "GTC"}}
        self._req("PUT", f"{BASE_URL}/accounts/{account_id}/trades/{trade_id}/orders", json=payload, timeout=10)

    def close_trade(self, account_id: str, trade_id: str):
        self._req("PUT", f"{BASE_URL}/accounts/{account_id}/trades/{trade_id}/close", timeout=10)


def _open_bundle(primary_name: str, alias_name: str):
    p1 = os.path.join(MODELS_DIR, primary_name)
    p2 = os.path.join(MODELS_DIR, alias_name)
    with open(p1 if os.path.exists(p1) else p2, "rb") as f:
        return pickle.load(f)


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


def quote_to_account_fx(quote_ccy: str, acct_ccy: str, prices: dict) -> float:
    if quote_ccy == acct_ccy:
        return 1.0
    if acct_ccy == "GBP":
        if quote_ccy == "USD":
            return 1.0 / prices["GBP_USD"]["mid"]
        if quote_ccy == "EUR":
            return prices["EUR_GBP"]["mid"]
    if acct_ccy == "USD":
        if quote_ccy == "EUR":
            return prices["EUR_USD"]["mid"] if "EUR_USD" in prices else (prices["EUR_GBP"]["mid"] * prices["GBP_USD"]["mid"])
    return 1.0


def run_cycle(client: OandaClient, dry_run: bool, close_all_old: bool = False):
    summaries = {k: client.get_summary(aid) for k, aid in ACCOUNTS.items()}
    trades_by_acc = {k: client.get_open_trades(aid) for k, aid in ACCOUNTS.items()}

    if close_all_old:
        for k, aid in ACCOUNTS.items():
            for tr in trades_by_acc[k]:
                print(f"  [RESET-CLEANUP] Closing existing open trade {tr['id']} ({tr['instrument']}) on {k}")
                if not dry_run:
                    client.close_trade(aid, tr["id"])
        if not dry_run:
            trades_by_acc = {k: client.get_open_trades(aid) for k, aid in ACCOUNTS.items()}

    prices = client.get_prices(
        ACCOUNTS["T1_PORTFOLIO"],
        "NAS100_USD,SPX500_USD,US30_USD,XAU_USD,DE30_EUR,GBP_USD,EUR_GBP",
    )

    now_utc = pd.Timestamp.now(tz="UTC")
    now_ny = now_utc.tz_convert(NY_TZ)
    ny_hr = now_ny.hour + now_ny.minute / 60.0
    is_intraday_flat_window = (ny_hr >= 16.75) or (ny_hr < 9.0)

    bal_str = " | ".join([f"{k}: {summaries[k]['currency']} {float(summaries[k]['balance']):,.2f} ({len(trades_by_acc[k])} open)" for k in ACCOUNTS])
    print(f"[{now_utc.strftime('%Y-%m-%d %H:%M UTC')} | NY {now_ny.strftime('%H:%M ET')}] {bal_str}")
    print(
        f"  Mid/Spread -> NAS100: {prices['NAS100_USD']['mid']:.1f} (sp={prices['NAS100_USD']['spread']:.2f}) | "
        f"XAU: ${prices['XAU_USD']['mid']:.2f} (sp={prices['XAU_USD']['spread']:.2f}) | "
        f"DE30: {prices['DE30_EUR']['mid']:.1f} (sp={prices['DE30_EUR']['spread']:.2f}) | "
        f"GBP/USD: {prices['GBP_USD']['mid']:.4f}"
    )

    state = load_state()
    open_ids = {tr["id"] for lst in trades_by_acc.values() for tr in lst}
    state["trades"] = {tid: meta for tid, meta in state.get("trades", {}).items() if tid in open_ids}

    # 1. Manage ALL Open Trades (Flat 16:45 ET, Breakeven @ +1.0R -> +0.05R, MaxHold)
    for acc_key, aid in ACCOUNTS.items():
        for tr in trades_by_acc[acc_key]:
            tag = tr.get("clientExtensions", {}).get("tag", "")
            spec = ENG_SPECS.get(tag)
            inst = tr["instrument"]
            entry = float(tr["price"])
            side = 1 if float(tr["currentUnits"]) > 0 else -1
            meta = state["trades"].get(tr["id"])
            if not meta:
                sl_order_px = float(tr.get("stopLossOrder", {}).get("price", entry - side * 1.0))
                is_be_already = (side == 1 and sl_order_px >= entry) or (side == -1 and sl_order_px <= entry)
                sl_d_est = abs(entry - sl_order_px) if not is_be_already else max(1e-6, 0.01 * entry)
                meta = {
                    "sl_dist": sl_d_est,
                    "max_hours": spec["max_hours"] if spec else 48.0,
                    "be_moved": is_be_already,
                    "flat_et": spec["flat_et"] if spec else False,
                }
                state["trades"][tr["id"]] = meta

            px = prices[inst]["bid"] if side == 1 else prices[inst]["ask"]
            sl_d = meta["sl_dist"]
            r_now = ((px - entry) / sl_d) if side == 1 else ((entry - px) / sl_d)
            age_hrs = (now_utc - pd.Timestamp(tr["openTime"])).total_seconds() / 3600.0

            if meta.get("flat_et") and is_intraday_flat_window:
                print(f"  -> [{acc_key}] Flat 16:45 ET triggered for {tag} ({tr['id']}), closing trade.")
                if not dry_run:
                    try:
                        client.close_trade(aid, tr["id"])
                    except Exception as e:
                        print(f"  [WARN] close_trade failed ({tag}): {e}")
            elif age_hrs >= meta["max_hours"]:
                print(f"  -> [{acc_key}] MaxHold reached for {tag} ({tr['id']}), closing trade.")
                if not dry_run:
                    try:
                        client.close_trade(aid, tr["id"])
                    except Exception as e:
                        print(f"  [WARN] close_trade failed ({tag}): {e}")
            elif not meta.get("be_moved") and r_now >= 1.0:
                new_sl = entry + 0.05 * sl_d if side == 1 else entry - 0.05 * sl_d
                print(f"  -> [{acc_key}] Moving {tag} ({tr['id']}) SL to Breakeven (+0.05R = {new_sl:.2f})")
                if not dry_run:
                    try:
                        client.move_sl(aid, tr["id"], inst, new_sl)
                        meta["be_moved"] = True
                    except Exception as e:
                        print(f"  [WARN] move_sl failed ({tag}): {e}")

    # 2. Fetch Completed Candles & Evaluate Verified Signals
    raw_de_h1 = client.get_candles("DE30_EUR", "H1", 1500)
    raw_xau_h1 = client.get_candles("XAU_USD", "H1", 2500)
    raw_nas_h1 = client.get_candles("NAS100_USD", "H1", 1500)

    sigs = eval_htf_signals(raw_de_h1, raw_xau_h1)

    # Intraday NY engines only need to evaluate during active NY hours (09:30 - 15:45 ET; <=16.25 allows cron jitter on 16:00 bar close)
    if 9.5 <= ny_hr <= 16.25:
        raw_nas_m5 = client.get_candles("NAS100_USD", "M5", 5000)
        raw_spx_m5 = client.get_candles("SPX500_USD", "M5", 5000)
        raw_us30_m5 = client.get_candles("US30_USD", "M5", 5000)
        raw_xau_m5 = client.get_candles("XAU_USD", "M5", 5000)
        nas_sp = float(prices["NAS100_USD"]["spread"])

        # 15m Dataset -> NAS15M_U4_Q4 & NAS15M_VWAP_BASE
        df15, side15_u4, side15_vw = build_nas_intraday_features(
            raw_nas_m5, raw_spx_m5, raw_us30_m5, raw_xau_m5, raw_nas_h1, "15min", nas_sp
        )
        b15 = _open_bundle("verified_nas15m_u4_regq4.pkl", "b15.pkl")
        s15 = score_bundle_last_bar(b15, df15, side15_u4)
        if s15:
            sigs.append(s15)

        if int(side15_vw[-1]) != 0:
            sl_vw = 2.0 * float(df15["atr14"].iloc[-1])
            if sl_vw >= 0.0003 * float(df15["Close"].iloc[-1]):
                sigs.append(("NAS15M_VWAP_BASE", int(side15_vw[-1]), sl_vw, str(df15.index[-1]), "15min"))

        # 10m Dataset -> NAS10M_U4_Q4
        df10, side10_u4, _ = build_nas_intraday_features(
            raw_nas_m5, raw_spx_m5, raw_us30_m5, raw_xau_m5, raw_nas_h1, "10min", nas_sp
        )
        b10 = _open_bundle("verified_nas10m_u4_regq4.pkl", "b10.pkl")
        s10 = score_bundle_last_bar(b10, df10, side10_u4)
        if s10:
            sigs.append(s10)

        # 30m Dataset -> NAS30M_U4_PURG
        df30, side30_u4, _ = build_nas_intraday_features(
            raw_nas_m5, raw_spx_m5, raw_us30_m5, raw_xau_m5, raw_nas_h1, "30min", nas_sp
        )
        b30 = _open_bundle("verified_nas30m_u4_purged.pkl", "b30.pkl")
        s30 = score_bundle_last_bar(b30, df30, side30_u4)
        if s30:
            sigs.append(s30)
    else:
        print(f"  NY Intraday Playbooks idle outside 09:30-16:00 ET (now {now_ny.strftime('%H:%M ET')}).")

    # 3. Execute Signals With Strict Zero-Hedge & Exact Account-Currency Sizing
    if not sigs:
        print("  No new verified engine signals on latest closed bars.")
    for tag, side, sl_d, bar_ts, tf_lbl in sigs:
        if state["last_bar"].get(tag) == bar_ts:
            continue
        # Only enter if the bar closed recently (prevents stale signal entry hours later)
        bar_dt = pd.Timestamp(bar_ts)
        tf_min = 240 if tf_lbl == "4h" else (480 if tf_lbl == "8h" else int(tf_lbl.replace("min", "")))
        close_dt = bar_dt + pd.Timedelta(minutes=tf_min)
        if (now_utc - close_dt).total_seconds() > max(600, tf_min * 60):
            continue

        spec = ENG_SPECS[tag]
        acc_key, inst = spec["acc"], spec["inst"]
        aid = ACCOUNTS[acc_key]
        if any(tr["instrument"] == inst for tr in trades_by_acc[acc_key]):
            print(f"  SKIP [{acc_key}:{tag}] zero-hedge rule: open position already exists on {inst}")
            state["last_bar"][tag] = bar_ts
            continue

        acct_ccy = summaries[acc_key]["currency"]
        bal = float(summaries[acc_key]["balance"])
        meta = INST_META[inst]
        fx_mult = quote_to_account_fx(meta["quote"], acct_ccy, prices)
        sl_d_acct = sl_d * fx_mult
        risk_acct = bal * spec["risk"]
        units_abs = max(meta["min_units"], round(risk_acct / sl_d_acct, meta["units_prec"]))
        units = units_abs * side

        px = prices[inst]["ask"] if side == 1 else prices[inst]["bid"]
        sl_px = px - side * sl_d
        tp_px = px + side * spec["tp_mult"] * sl_d

        print(
            f"  SIGNAL [{acc_key}:{tag}] {inst} {'BUY' if side==1 else 'SELL'} {units_abs:.{meta['units_prec']}f} units "
            f"@ ~{px:.{meta['px_prec']}f} | SL={sl_px:.{meta['px_prec']}f} | TP={tp_px:.{meta['px_prec']}f} | Risk={acct_ccy} {risk_acct:.2f}"
        )
        if not dry_run:
            try:
                res = client.place_order(aid, inst, units, sl_px, tp_px, tag)
                tid = res.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
                if tid:
                    state["trades"][tid] = {
                        "sl_dist": sl_d,
                        "max_hours": spec["max_hours"],
                        "be_moved": False,
                        "flat_et": spec["flat_et"],
                    }
                    trades_by_acc[acc_key].append({"id": tid, "instrument": inst, "currentUnits": str(units)})
                state["last_bar"][tag] = bar_ts
            except Exception as e:
                print(f"  [WARN] place_order failed ({tag}): {e}")

    if not dry_run:
        save_state(state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true", help="Run one check and exit")
    p.add_argument("--dry-run", action="store_true", help="Do not send live orders")
    p.add_argument("--close-old", action="store_true", help="Close all existing open trades before running")
    args = p.parse_args()

    token = os.environ.get("OANDA_API_KEY", "").strip()
    if not token:
        raise RuntimeError("Set OANDA_API_KEY environment variable first.")
    client = OandaClient(token)

    if args.once:
        run_cycle(client, args.dry_run, close_all_old=args.close_old)
        return

    print("Starting Verified Zero-Hedge OANDA Demo Auto-Trader...")
    while True:
        try:
            run_cycle(client, args.dry_run)
        except Exception as e:
            print(f"Cycle error: {e}")
        time.sleep(300)


if __name__ == "__main__":
    main()
