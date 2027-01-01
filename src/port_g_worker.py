"""
PORT_G: TURBO_100PM Execution Worker for OANDA Account 777 (101-004-39173136-018)
================================================================================
Runs all 12 backtested engines across 4 uncorrelated assets under strict per-asset
Zero-Hedge caps (0.50% risk per trade, exact backtest signal & exit parity):

1. XAU_USD (cap=6): XAU_5M_Comex, XAU_15M_Lon, XAU_1H_Sweep, XAU_30M_Pre,
                    XAU_1H_PDH, XAU_1H_VWAP, XAU_30M_D72
2. NAS100_USD (cap=8): NAS_5M_ED8_M30F, NAS_15M_ED4_TP15, NAS_15M_ED4_H1F
3. SPX500_USD (cap=4): SPX_15M_D24
4. XAG_USD (cap=2): XAG_1H_ED24
"""
import argparse
import json
import os
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://api-fxpractice.oanda.com/v3"
ACCOUNT_ID = os.environ.get("OANDA_777_ACCOUNT_ID", "101-004-39173136-018")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "results", "port_g_777_state.json")
NY_TZ = ZoneInfo("America/New_York")

RISK_PER_TRADE = 0.005
BASKET_LOCK_R = 0.0
LABEL = "777"
CAPS = {"XAU_USD": 6, "NAS100_USD": 8, "SPX500_USD": 4, "XAG_USD": 2}

INST_META = {
    "XAU_USD":    {"px_prec": 3, "units_prec": 1, "min_units": 0.1,  "quote": "USD"},
    "NAS100_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
    "SPX500_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
    "XAG_USD":    {"px_prec": 5, "units_prec": 0, "min_units": 1.0,  "quote": "USD"},
}

ENGINES = {
    # XAU_USD (7 engines -> shared cap=6)
    "XAU_5M_Comex":     {"inst": "XAU_USD",    "tf": "M5",  "sl_m": 6.0, "tp_r": 0.0, "trail_m": 3.78,  "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_15M_Lon":      {"inst": "XAU_USD",    "tf": "M15", "sl_m": 4.5, "tp_r": 0.0, "trail_m": 2.835, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_1H_Sweep":     {"inst": "XAU_USD",    "tf": "H1",  "sl_m": 2.0, "tp_r": 2.5, "trail_m": 0.0,   "be": True,  "max_h": 12.0, "flat_ny": 16.5},
    "XAU_30M_Pre":      {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 0.0, "trail_m": 2.205, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_1H_PDH":       {"inst": "XAU_USD",    "tf": "H1",  "sl_m": 2.5, "tp_r": 0.0, "trail_m": 1.575, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_1H_VWAP":      {"inst": "XAU_USD",    "tf": "H1",  "sl_m": 2.5, "tp_r": 0.0, "trail_m": 1.575, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_30M_D72":      {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 3.0, "trail_m": 0.0,   "be": False, "max_h": 48.0, "flat_ny": None},
    # NAS100_USD (3 engines -> shared cap=8)
    "NAS_5M_ED8_M30F":  {"inst": "NAS100_USD", "tf": "M5",  "sl_m": 2.5, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 6.0,  "flat_ny": 16.75},
    "NAS_15M_ED4_TP15": {"inst": "NAS100_USD", "tf": "M15", "sl_m": 2.5, "tp_r": 1.5, "trail_m": 0.0,   "be": False, "max_h": 6.0,  "flat_ny": 16.75},
    "NAS_15M_ED4_H1F":  {"inst": "NAS100_USD", "tf": "M15", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 6.0,  "flat_ny": 16.75},
    # SPX500_USD (1 engine -> cap=4)
    "SPX_15M_D24":      {"inst": "SPX500_USD", "tf": "M15", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 10.0, "flat_ny": 16.75},
    # XAG_USD (1 engine -> cap=2)
    "XAG_1H_ED24":      {"inst": "XAG_USD",    "tf": "H1",  "sl_m": 2.5, "tp_r": 0.0, "trail_m": 1.6,   "be": False, "max_h": 64.0, "flat_ny": None},
}


class OandaClient:
    def __init__(self, token: str):
        self.sess = requests.Session()
        self.sess.headers.update({
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        })

    def get_summary(self, aid: str) -> dict:
        r = self.sess.get(f"{BASE_URL}/accounts/{aid}/summary", timeout=15)
        r.raise_for_status()
        return r.json()["account"]

    def get_open_trades(self, aid: str) -> list:
        r = self.sess.get(f"{BASE_URL}/accounts/{aid}/openTrades", timeout=15)
        r.raise_for_status()
        return r.json().get("trades", [])

    def get_prices(self, aid: str, instruments: list) -> dict:
        r = self.sess.get(f"{BASE_URL}/accounts/{aid}/pricing", params={"instruments": ",".join(instruments)}, timeout=15)
        r.raise_for_status()
        out = {}
        for p in r.json().get("prices", []):
            bid = float(p["bids"][0]["price"])
            ask = float(p["asks"][0]["price"])
            out[p["instrument"]] = {"bid": bid, "ask": ask, "mid": 0.5 * (bid + ask), "spread": ask - bid}
        return out

    def get_candles(self, inst: str, gran: str, count: int, to_time: str | None = None) -> pd.DataFrame:
        params = {"granularity": gran, "count": count, "price": "M"}
        if to_time:
            params["to"] = to_time
        r = self.sess.get(f"{BASE_URL}/instruments/{inst}/candles", params=params, timeout=20)
        r.raise_for_status()
        rows = []
        for c in r.json().get("candles", []):
            if not c.get("complete", False):
                continue
            m = c["mid"]
            rows.append((c["time"], float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"]), int(c.get("volume", 1))))
        df = pd.DataFrame(rows, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
        return df.set_index("Datetime").sort_index()

    def get_candles_deep_h1(self, inst: str, pages: int = 2) -> pd.DataFrame:
        chunks = []
        to_t = None
        for _ in range(pages):
            df_c = self.get_candles(inst, "H1", 5000, to_time=to_t)
            if df_c.empty:
                break
            chunks.append(df_c)
            to_t = df_c.index[0].strftime("%Y-%m-%dT%H:%M:%SZ")
        out = pd.concat(chunks).sort_index() if chunks else pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        return out[~out.index.duplicated(keep="first")]

    def place_order(self, aid: str, inst: str, units: float, sl_px: float, tp_px: float | None, tag: str) -> dict:
        meta = INST_META[inst]
        u_str = f"{units:.{meta['units_prec']}f}" if meta["units_prec"] > 0 else f"{int(round(units))}"
        order = {
            "type": "MARKET",
            "instrument": inst,
            "units": u_str,
            "timeInForce": "FOK",
            "positionFill": "DEFAULT",
            "stopLossOnFill": {"price": f"{sl_px:.{meta['px_prec']}f}", "timeInForce": "GTC"},
            "clientExtensions": {"tag": tag},
        }
        if tp_px is not None:
            order["takeProfitOnFill"] = {"price": f"{tp_px:.{meta['px_prec']}f}", "timeInForce": "GTC"}
        r = self.sess.post(f"{BASE_URL}/accounts/{aid}/orders", json={"order": order}, timeout=15)
        r.raise_for_status()
        return r.json()

    def move_sl(self, aid: str, tid: str, inst: str, new_sl: float):
        meta = INST_META[inst]
        r = self.sess.put(
            f"{BASE_URL}/accounts/{aid}/trades/{tid}/orders",
            json={"stopLoss": {"price": f"{new_sl:.{meta['px_prec']}f}", "timeInForce": "GTC"}},
            timeout=15,
        )
        r.raise_for_status()

    def close_trade(self, aid: str, tid: str):
        r = self.sess.put(f"{BASE_URL}/accounts/{aid}/trades/{tid}/close", timeout=15)
        r.raise_for_status()


def quote_to_account_fx(quote_ccy: str, acct_ccy: str, prices: dict) -> float:
    if quote_ccy == acct_ccy:
        return 1.0
    if quote_ccy == "USD" and acct_ccy == "GBP":
        return 1.0 / prices["GBP_USD"]["mid"]
    if quote_ccy == "USD" and acct_ccy == "EUR":
        return 1.0 / prices["EUR_USD"]["mid"]
    raise ValueError(f"Unsupported FX pair {quote_ccy}->{acct_ccy}")


def compute_htf_dir(df_src: pd.DataFrame, rule: str, delta: pd.Timedelta, fast: bool = False) -> pd.Series:
    htf = df_src.resample(rule, label="left", closed="left").agg({"Close": "last"}).dropna()
    if len(df_src) >= 2:
        step = df_src.index[-1] - df_src.index[-2]
    else:
        step = pd.Timedelta(hours=1)
    last_end = df_src.index[-1] + step
    htf = htf[(htf.index + delta) <= last_end]
    if fast:
        e1 = htf["Close"].ewm(span=20, adjust=False).mean()
        e2 = htf["Close"].ewm(span=50, adjust=False).mean()
    else:
        e1 = htf["Close"].ewm(span=50, adjust=False).mean()
        e2 = htf["Close"].ewm(span=200, adjust=False).mean()
    s = np.where((htf["Close"] > e1) & (e1 > e2), 1, np.where((htf["Close"] < e1) & (e1 < e2), -1, 0))
    return pd.Series(s, index=htf.index + delta)


def add_common_ind(df: pd.DataFrame) -> pd.DataFrame:
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    loc = df.index.tz_convert(NY_TZ)
    df["ny_hr"] = loc.hour + loc.minute / 60.0
    rday_dt = (loc + pd.Timedelta(hours=7)).normalize()
    df["rday"] = rday_dt.date
    return df


def eval_all_signals(client: OandaClient) -> list:
    sigs = []
    h1_data = {
        "XAU_USD":    client.get_candles_deep_h1("XAU_USD", pages=2),
        "NAS100_USD": client.get_candles_deep_h1("NAS100_USD", pages=2),
        "SPX500_USD": client.get_candles_deep_h1("SPX500_USD", pages=2),
        "XAG_USD":    client.get_candles_deep_h1("XAG_USD", pages=1),
    }

    htf = {
        ("XAU_USD", "D1"):    compute_htf_dir(h1_data["XAU_USD"], "1D", pd.Timedelta(hours=24), fast=False),
        ("XAU_USD", "H4"):    compute_htf_dir(h1_data["XAU_USD"], "4h", pd.Timedelta(hours=4),  fast=False),
        ("NAS100_USD", "H4"): compute_htf_dir(h1_data["NAS100_USD"], "4h", pd.Timedelta(hours=4), fast=False),
        ("NAS100_USD", "H1f"): compute_htf_dir(h1_data["NAS100_USD"], "1h", pd.Timedelta(hours=1), fast=True),
        ("SPX500_USD", "D1"): compute_htf_dir(h1_data["SPX500_USD"], "1D", pd.Timedelta(hours=24), fast=False),
        ("XAG_USD", "H4"):    compute_htf_dir(h1_data["XAG_USD"], "4h", pd.Timedelta(hours=4),  fast=False),
    }

    # --- 1. XAU M5 (XAU_5M_Comex) ---
    dx5 = add_common_ind(client.get_candles("XAU_USD", "M5", 500))
    dx5["dh288"] = dx5["High"].shift(1).rolling(288).max()
    dx5["dl288"] = dx5["Low"].shift(1).rolling(288).min()
    dx5["er72"] = (dx5["Close"] - dx5["Close"].shift(72)).abs() / (dx5["Close"].diff().abs().rolling(72).sum() + 1e-9)
    dx5["d1_d"] = htf[("XAU_USD", "D1")].reindex(dx5.index, method="ffill").fillna(0)
    dx5 = dx5.dropna()
    if len(dx5) >= 4:
        for k_off in (-2, -1):
            r, p = dx5.iloc[k_off], dx5.iloc[k_off - 1]
            hr = float(r["ny_hr"])
            if 7.0 <= hr <= 11.5 and r["er72"] >= 0.22:
                if r["d1_d"] == 1 and r["Close"] > r["dh288"] and p["Close"] <= r["dh288"]:
                    sigs.append(("XAU_5M_Comex", 1, float(r["atr14"]), str(dx5.index[k_off]), 5))
                elif r["d1_d"] == -1 and r["Close"] < r["dl288"] and p["Close"] >= r["dl288"]:
                    sigs.append(("XAU_5M_Comex", -1, float(r["atr14"]), str(dx5.index[k_off]), 5))

    # --- 2. XAU M15 (XAU_15M_Lon) ---
    dx15 = add_common_ind(client.get_candles("XAU_USD", "M15", 250))
    dx15["dh96"] = dx15["High"].shift(1).rolling(96).max()
    dx15["dl96"] = dx15["Low"].shift(1).rolling(96).min()
    dx15["er24"] = (dx15["Close"] - dx15["Close"].shift(24)).abs() / (dx15["Close"].diff().abs().rolling(24).sum() + 1e-9)
    dx15["d1_d"] = htf[("XAU_USD", "D1")].reindex(dx15.index, method="ffill").fillna(0)
    dx15 = dx15.dropna()
    if len(dx15) >= 3:
        r, p = dx15.iloc[-1], dx15.iloc[-2]
        hr = float(r["ny_hr"])
        if 2.0 <= hr <= 5.0 and r["er24"] >= 0.22:
            if r["d1_d"] == 1 and r["Close"] > r["dh96"] and p["Close"] <= r["dh96"]:
                sigs.append(("XAU_15M_Lon", 1, float(r["atr14"]), str(dx15.index[-1]), 15))
            elif r["d1_d"] == -1 and r["Close"] < r["dl96"] and p["Close"] >= r["dl96"]:
                sigs.append(("XAU_15M_Lon", -1, float(r["atr14"]), str(dx15.index[-1]), 15))

    # --- 3. XAU M30 (XAU_30M_Pre & XAU_30M_D72) ---
    dx30 = add_common_ind(client.get_candles("XAU_USD", "M30", 250))
    dx30["dh12"] = dx30["High"].shift(1).rolling(12).max()
    dx30["dl12"] = dx30["Low"].shift(1).rolling(12).min()
    dx30["dh72"] = dx30["High"].shift(1).rolling(72).max()
    dx30["dl72"] = dx30["Low"].shift(1).rolling(72).min()
    dx30["er12"] = (dx30["Close"] - dx30["Close"].shift(12)).abs() / (dx30["Close"].diff().abs().rolling(12).sum() + 1e-9)
    dx30["h4_d"] = htf[("XAU_USD", "H4")].reindex(dx30.index, method="ffill").fillna(0)
    dx30["d1_d"] = htf[("XAU_USD", "D1")].reindex(dx30.index, method="ffill").fillna(0)
    dx30 = dx30.dropna()
    if len(dx30) >= 3:
        r, p = dx30.iloc[-1], dx30.iloc[-2]
        hr = float(r["ny_hr"]); ts30 = str(dx30.index[-1]); atr30 = float(r["atr14"])
        if any(abs(hr - tgt) < 0.05 for tgt in (23.0, 1.0, 7.0)) and r["er12"] >= 0.25:
            if r["h4_d"] == 1 and r["Close"] > r["dh12"]:
                sigs.append(("XAU_30M_Pre", 1, atr30, ts30, 30))
            elif r["h4_d"] == -1 and r["Close"] < r["dl12"]:
                sigs.append(("XAU_30M_Pre", -1, atr30, ts30, 30))
        if not (16.75 <= hr <= 17.25):
            if r["d1_d"] == 1 and r["Close"] > r["dh72"] and p["Close"] <= r["dh72"]:
                sigs.append(("XAU_30M_D72", 1, atr30, ts30, 30))
            elif r["d1_d"] == -1 and r["Close"] < r["dl72"] and p["Close"] >= r["dl72"]:
                sigs.append(("XAU_30M_D72", -1, atr30, ts30, 30))

    # --- 4. XAU H1 (XAU_1H_Sweep, XAU_1H_PDH, XAU_1H_VWAP) ---
    dx1 = add_common_ind(h1_data["XAU_USD"].iloc[-300:].copy())
    dx1["dh24"] = dx1["High"].shift(1).rolling(24).max()
    dx1["dl24"] = dx1["Low"].shift(1).rolling(24).min()
    d = dx1["Close"].diff()
    g = d.clip(lower=0).rolling(3).mean()
    l = (-d.clip(upper=0)).rolling(3).mean()
    dx1["rsi3"] = 100.0 - 100.0 / (1.0 + g / (l + 1e-9))
    day_hi = dx1.groupby("rday")["High"].max().shift(1)
    day_lo = dx1.groupby("rday")["Low"].min().shift(1)
    dx1["pdh"] = dx1["rday"].map(day_hi)
    dx1["pdl"] = dx1["rday"].map(day_lo)
    tp = (dx1["High"] + dx1["Low"] + dx1["Close"]) / 3.0
    vol = dx1["Volume"].clip(lower=1.0)
    dx1["vwap"] = (tp * vol).groupby(dx1["rday"]).cumsum() / vol.groupby(dx1["rday"]).cumsum()
    dx1["h4_d"] = htf[("XAU_USD", "H4")].reindex(dx1.index, method="ffill").fillna(0)
    dx1["d1_d"] = htf[("XAU_USD", "D1")].reindex(dx1.index, method="ffill").fillna(0)
    dx1 = dx1.dropna()
    if len(dx1) >= 3:
        r, p = dx1.iloc[-1], dx1.iloc[-2]
        hr = float(r["ny_hr"]); ts1 = str(dx1.index[-1]); atr1 = float(r["atr14"])
        if 8.0 <= hr <= 13.0:
            if r["h4_d"] == 1 and r["Low"] < r["dl24"] and r["Close"] > r["dl24"] and r["Close"] > r["Open"]:
                sigs.append(("XAU_1H_Sweep", 1, atr1, ts1, 60))
            elif r["h4_d"] == -1 and r["High"] > r["dh24"] and r["Close"] < r["dh24"] and r["Close"] < r["Open"]:
                sigs.append(("XAU_1H_Sweep", -1, atr1, ts1, 60))
        if 7.0 <= hr <= 12.0:
            if r["d1_d"] == 1 and r["Close"] > r["pdh"] and p["Close"] <= r["pdh"]:
                sigs.append(("XAU_1H_PDH", 1, atr1, ts1, 60))
            elif r["d1_d"] == -1 and r["Close"] < r["pdl"] and p["Close"] >= r["pdl"]:
                sigs.append(("XAU_1H_PDH", -1, atr1, ts1, 60))
            if r["d1_d"] == 1 and r["Close"] > r["vwap"] and p["rsi3"] < 20 and r["Close"] > r["Open"]:
                sigs.append(("XAU_1H_VWAP", 1, atr1, ts1, 60))
            elif r["d1_d"] == -1 and r["Close"] < r["vwap"] and p["rsi3"] > 80 and r["Close"] < r["Open"]:
                sigs.append(("XAU_1H_VWAP", -1, atr1, ts1, 60))

    # --- 5. NAS100 M5 (NAS_5M_ED8_M30F) ---
    dn5 = add_common_ind(client.get_candles("NAS100_USD", "M5", 1200))
    dn5["dh96"] = dn5["High"].shift(1).rolling(96).max()
    dn5["dl96"] = dn5["Low"].shift(1).rolling(96).min()
    dn5["er48"] = (dn5["Close"] - dn5["Close"].shift(48)).abs() / (dn5["Close"].diff().abs().rolling(48).sum() + 1e-9)
    m30_s = compute_htf_dir(dn5, "30min", pd.Timedelta(minutes=30), fast=True)
    dn5["m30_f"] = m30_s.reindex(dn5.index, method="ffill").fillna(0)
    dn5 = dn5.dropna()
    if len(dn5) >= 4:
        for k_off in (-2, -1):
            r, p = dn5.iloc[k_off], dn5.iloc[k_off - 1]
            hr = float(r["ny_hr"])
            if 9.5 <= hr <= 15.75 and r["er48"] >= 0.18:
                if r["m30_f"] == 1 and r["Close"] > r["dh96"] and p["Close"] <= r["dh96"]:
                    sigs.append(("NAS_5M_ED8_M30F", 1, float(r["atr14"]), str(dn5.index[k_off]), 5))
                elif r["m30_f"] == -1 and r["Close"] < r["dl96"] and p["Close"] >= r["dl96"]:
                    sigs.append(("NAS_5M_ED8_M30F", -1, float(r["atr14"]), str(dn5.index[k_off]), 5))

    # --- 6. NAS100 M15 (NAS_15M_ED4_TP15 & NAS_15M_ED4_H1F) ---
    dn15 = add_common_ind(client.get_candles("NAS100_USD", "M15", 250))
    dn15["dh16"] = dn15["High"].shift(1).rolling(16).max()
    dn15["dl16"] = dn15["Low"].shift(1).rolling(16).min()
    dn15["er48"] = (dn15["Close"] - dn15["Close"].shift(48)).abs() / (dn15["Close"].diff().abs().rolling(48).sum() + 1e-9)
    dn15["h4_d"] = htf[("NAS100_USD", "H4")].reindex(dn15.index, method="ffill").fillna(0)
    dn15["h1_f"] = htf[("NAS100_USD", "H1f")].reindex(dn15.index, method="ffill").fillna(0)
    dn15 = dn15.dropna()
    if len(dn15) >= 3:
        r, p = dn15.iloc[-1], dn15.iloc[-2]
        hr = float(r["ny_hr"]); ts15 = str(dn15.index[-1]); atr15 = float(r["atr14"])
        if 9.5 <= hr <= 15.75:
            if r["er48"] >= 0.18:
                if r["h4_d"] == 1 and r["Close"] > r["dh16"] and p["Close"] <= r["dh16"]:
                    sigs.append(("NAS_15M_ED4_TP15", 1, atr15, ts15, 15))
                elif r["h4_d"] == -1 and r["Close"] < r["dl16"] and p["Close"] >= r["dl16"]:
                    sigs.append(("NAS_15M_ED4_TP15", -1, atr15, ts15, 15))
            if r["er48"] >= 0.20:
                if r["h1_f"] == 1 and r["Close"] > r["dh16"] and p["Close"] <= r["dh16"]:
                    sigs.append(("NAS_15M_ED4_H1F", 1, atr15, ts15, 15))
                elif r["h1_f"] == -1 and r["Close"] < r["dl16"] and p["Close"] >= r["dl16"]:
                    sigs.append(("NAS_15M_ED4_H1F", -1, atr15, ts15, 15))

    # --- 7. SPX500 M15 (SPX_15M_D24) ---
    ds15 = add_common_ind(client.get_candles("SPX500_USD", "M15", 250))
    ds15["dh96"] = ds15["High"].shift(1).rolling(96).max()
    ds15["dl96"] = ds15["Low"].shift(1).rolling(96).min()
    ds15["d1_d"] = htf[("SPX500_USD", "D1")].reindex(ds15.index, method="ffill").fillna(0)
    ds15 = ds15.dropna()
    if len(ds15) >= 3:
        r, p = ds15.iloc[-1], ds15.iloc[-2]
        if 9.5 <= float(r["ny_hr"]) <= 11.75:
            if r["d1_d"] == 1 and r["Close"] > r["dh96"] and p["Close"] <= r["dh96"]:
                sigs.append(("SPX_15M_D24", 1, float(r["atr14"]), str(ds15.index[-1]), 15))
            elif r["d1_d"] == -1 and r["Close"] < r["dl96"] and p["Close"] >= r["dl96"]:
                sigs.append(("SPX_15M_D24", -1, float(r["atr14"]), str(ds15.index[-1]), 15))

    # --- 8. XAG H1 (XAG_1H_ED24) ---
    dxag = add_common_ind(h1_data["XAG_USD"].iloc[-200:].copy())
    dxag["dh24"] = dxag["High"].shift(1).rolling(24).max()
    dxag["dl24"] = dxag["Low"].shift(1).rolling(24).min()
    dxag["er12"] = (dxag["Close"] - dxag["Close"].shift(12)).abs() / (dxag["Close"].diff().abs().rolling(12).sum() + 1e-9)
    dxag["h4_d"] = htf[("XAG_USD", "H4")].reindex(dxag.index, method="ffill").fillna(0)
    dxag = dxag.dropna()
    if len(dxag) >= 3:
        r, p = dxag.iloc[-1], dxag.iloc[-2]
        hr = float(r["ny_hr"])
        if any(abs(hr - tgt) < 0.05 for tgt in (23.0, 1.0, 7.0)) and r["er12"] >= 0.22:
            if r["h4_d"] == 1 and r["Close"] > r["dh24"] and p["Close"] <= r["dh24"]:
                sigs.append(("XAG_1H_ED24", 1, float(r["atr14"]), str(dxag.index[-1]), 60))
            elif r["h4_d"] == -1 and r["Close"] < r["dl24"] and p["Close"] >= r["dl24"]:
                sigs.append(("XAG_1H_ED24", -1, float(r["atr14"]), str(dxag.index[-1]), 60))

    return sigs


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"trades": {}, "last_bar": {}}


def save_state(st: dict):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)


def run_cycle(client: OandaClient, dry_run: bool = False):
    state = load_state()
    now_utc = pd.Timestamp.now(tz="UTC")
    now_ny = now_utc.tz_convert(NY_TZ)
    ny_hr = now_ny.hour + now_ny.minute / 60.0

    prices = client.get_prices(ACCOUNT_ID, ["XAU_USD", "NAS100_USD", "SPX500_USD", "XAG_USD", "GBP_USD", "EUR_USD"])
    print(f"[{now_ny.strftime('%Y-%m-%d %H:%M ET')}] XAU={prices['XAU_USD']['mid']:.2f} NAS={prices['NAS100_USD']['mid']:.1f} SPX={prices['SPX500_USD']['mid']:.1f} XAG={prices['XAG_USD']['mid']:.3f}", flush=True)

    summary = client.get_summary(ACCOUNT_ID)
    open_tr = client.get_open_trades(ACCOUNT_ID)
    bal = float(summary["balance"])
    ccy = summary["currency"]
    print(f"  Account {LABEL} (PORT_G_TURBO_100PM, Lock={BASKET_LOCK_R:.1f}R) | Bal={ccy} {bal:,.2f} | NAV={float(summary['NAV']):,.2f} | Open={len(open_tr)}", flush=True)

    # 1. Manage Open Trades (EOD Flat, MaxHold, Trailing @ +1.5R, BE @ +1.0R)
    open_r_sum = 0.0
    surviving_open = []
    for tr in open_tr:
        tid = tr["id"]
        inst = tr["instrument"]
        tag = tr.get("clientExtensions", {}).get("tag", "UNKNOWN")
        spec = ENGINES.get(tag)
        side = 1 if float(tr["currentUnits"]) > 0 else -1
        entry = float(tr["price"])
        cur_sl = float(tr["stopLossOrder"]["price"]) if "stopLossOrder" in tr else (entry - side * 0.01 * entry)
        meta = state["trades"].get(tid)
        if not meta:
            sl_d = abs(entry - cur_sl)
            if sl_d < 0.0003 * entry:
                sl_d = 0.005 * entry
            tr_m = spec["trail_m"] if spec else 0.0
            sl_m = spec["sl_m"] if (spec and spec["sl_m"] > 0) else 1.0
            meta = {
                "sl_dist": sl_d,
                "trail_dist": (sl_d * (tr_m / sl_m)) if tr_m > 0 else 0.0,
                "best_px": entry,
                "max_h": spec["max_h"] if spec else 48.0,
                "be": spec["be"] if spec else False,
                "be_done": False,
                "flat_ny": spec["flat_ny"] if spec else None,
            }
            state["trades"][tid] = meta

        px = prices[inst]["bid"] if side == 1 else prices[inst]["ask"]
        sl_d = meta["sl_dist"]
        r_now = ((px - entry) / sl_d) if side == 1 else ((entry - px) / sl_d)
        age_h = (now_utc - pd.Timestamp(tr["openTime"])).total_seconds() / 3600.0

        if side == 1 and px > meta.get("best_px", entry):
            meta["best_px"] = px
        elif side == -1 and px < meta.get("best_px", entry):
            meta["best_px"] = px
        best_move = (meta["best_px"] - entry) if side == 1 else (entry - meta["best_px"])

        closed_now = False
        if meta["flat_ny"] is not None and ny_hr >= meta["flat_ny"] and ny_hr < 17.25:
            print(f"    -> [{LABEL}] EOD Flat ({meta['flat_ny']:.2f} ET) closing {tag} ({tid})", flush=True)
            if not dry_run:
                try:
                    client.close_trade(ACCOUNT_ID, tid)
                    closed_now = True
                except Exception as e:
                    print(f"    [WARN] close_trade EOD failed ({tag}): {e}", flush=True)
        elif age_h >= meta["max_h"]:
            print(f"    -> [{LABEL}] MaxHold ({meta['max_h']}h) closing {tag} ({tid})", flush=True)
            if not dry_run:
                try:
                    client.close_trade(ACCOUNT_ID, tid)
                    closed_now = True
                except Exception as e:
                    print(f"    [WARN] close_trade MaxHold failed ({tag}): {e}", flush=True)
        elif meta.get("trail_dist", 0.0) > 0.0 and best_move >= 1.5 * sl_d:
            nsl = meta["best_px"] - side * meta["trail_dist"]
            if (side == 1 and nsl > cur_sl) or (side == -1 and nsl < cur_sl):
                prec = INST_META[inst]["px_prec"]
                print(f"    -> [{LABEL}] Trail (+1.5R) {tag} ({tid}): {cur_sl:.{prec}f} -> {nsl:.{prec}f}", flush=True)
                if not dry_run:
                    try:
                        client.move_sl(ACCOUNT_ID, tid, inst, nsl)
                    except Exception as e:
                        print(f"    [WARN] move_sl Trail failed ({tag}): {e}", flush=True)
        elif meta["be"] and (not meta["be_done"]) and r_now >= 1.0:
            new_sl = entry + side * 0.05 * sl_d
            if (side == 1 and new_sl > cur_sl) or (side == -1 and new_sl < cur_sl):
                prec = INST_META[inst]["px_prec"]
                print(f"    -> [{LABEL}] BE (+0.05R) {tag} ({tid}): {cur_sl:.{prec}f} -> {new_sl:.{prec}f}", flush=True)
                if not dry_run:
                    try:
                        client.move_sl(ACCOUNT_ID, tid, inst, new_sl)
                        meta["be_done"] = True
                    except Exception as e:
                        print(f"    [WARN] move_sl BE failed ({tag}): {e}", flush=True)

        if not closed_now:
            open_r_sum += r_now
            surviving_open.append(tr)

    # 1b. Portfolio Basket Profit-Lock (closes all open trades when unrealized basket >= BASKET_LOCK_R)
    if BASKET_LOCK_R > 0.0 and surviving_open and open_r_sum >= BASKET_LOCK_R:
        print(f"    -> [{LABEL}] BASKET_LOCK (+{BASKET_LOCK_R:.1f}R) TRIGGERED! OpenR={open_r_sum:+.2f}R across {len(surviving_open)} trades -> closing all", flush=True)
        if not dry_run:
            closed_ids = set()
            for tr in surviving_open:
                try:
                    client.close_trade(ACCOUNT_ID, tr["id"])
                    closed_ids.add(tr["id"])
                except Exception as e:
                    print(f"    [WARN] Basket close failed ({tr['id']}): {e}", flush=True)
            state["trades"] = {tid: m for tid, m in state["trades"].items() if tid not in closed_ids}
            save_state(state)
        return
    open_tr = surviving_open

    # 2. Evaluate Signals & Place Orders Under Per-Asset Zero-Hedge Caps
    sigs = eval_all_signals(client)
    print(f"  Evaluated signals on closed bars: {len(sigs)} active", flush=True)

    for tag, side, atr_val, bar_ts, tf_min in sigs:
        spec = ENGINES[tag]
        inst = spec["inst"]
        bar_dt = pd.Timestamp(bar_ts)
        close_dt = bar_dt + pd.Timedelta(minutes=tf_min)
        if (now_utc - close_dt).total_seconds() > max(900, tf_min * 60):
            continue

        sl_d = spec["sl_m"] * atr_val
        if sl_d <= 0 or sl_d < 0.0003 * prices[inst]["mid"]:
            continue

        prev_ts = state["last_bar"].get(tag)
        if prev_ts and bar_ts <= prev_ts:
            continue

        open_inst = [tr for tr in open_tr if tr["instrument"] == inst]
        if any((1 if float(tr["currentUnits"]) > 0 else -1) != side for tr in open_inst):
            print(f"  SKIP [{tag}] Zero-hedge opposite position open on {inst}", flush=True)
            state["last_bar"][tag] = bar_ts
            continue

        if len(open_inst) >= CAPS[inst]:
            print(f"  SKIP [{tag}] Cap ({CAPS[inst]}) reached on {inst}", flush=True)
            state["last_bar"][tag] = bar_ts
            continue

        meta = INST_META[inst]
        fx_mult = quote_to_account_fx(meta["quote"], ccy, prices)
        units_abs = max(meta["min_units"], round((bal * RISK_PER_TRADE) / (sl_d * fx_mult), meta["units_prec"]))
        units = units_abs * side
        px = prices[inst]["ask"] if side == 1 else prices[inst]["bid"]
        sl_px = px - side * sl_d
        tp_px = (px + side * spec["tp_r"] * sl_d) if spec["tp_r"] > 0 else None
        tp_str = f"{tp_px:.{meta['px_prec']}f}" if tp_px is not None else "TRAIL"
        print(f"  SIGNAL [{LABEL}:{tag}] {inst} {'BUY' if side==1 else 'SELL'} {units_abs} @ ~{px:.{meta['px_prec']}f} | SL={sl_px:.{meta['px_prec']}f} | TP={tp_str}", flush=True)

        if not dry_run:
            try:
                res = client.place_order(ACCOUNT_ID, inst, units, sl_px, tp_px, tag)
                tid = res.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
                if not tid:
                    rsn = res.get("orderCancelTransaction", {}).get("reason", "NO_FILL")
                    print(f"  [WARN] Order not filled ({tag}): {rsn}", flush=True)
                    continue
                state["trades"][tid] = {
                    "sl_dist": sl_d,
                    "trail_dist": spec["trail_m"] * atr_val if spec["trail_m"] > 0 else 0.0,
                    "best_px": px,
                    "max_h": spec["max_h"],
                    "be": spec["be"],
                    "be_done": False,
                    "flat_ny": spec["flat_ny"],
                }
                open_tr.append({"id": tid, "instrument": inst, "currentUnits": str(units)})
                state["last_bar"][tag] = bar_ts
            except Exception as e:
                print(f"  [WARN] place_order failed ({tag}): {e}", flush=True)

    if not dry_run:
        open_ids = {tr["id"] for tr in open_tr}
        state["trades"] = {tid: m for tid, m in state["trades"].items() if tid in open_ids}
        save_state(state)


def main():
    global ACCOUNT_ID, STATE_FILE, RISK_PER_TRADE, BASKET_LOCK_R, LABEL
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--account-id", default=os.environ.get("OANDA_777_ACCOUNT_ID", ACCOUNT_ID))
    p.add_argument("--label", default=os.environ.get("PORT_G_LABEL", "777"))
    p.add_argument("--state-file", default=os.environ.get("PORT_G_STATE_FILE", STATE_FILE))
    p.add_argument("--risk", type=float, default=float(os.environ.get("PORT_G_RISK", RISK_PER_TRADE)))
    p.add_argument("--basket-lock-r", type=float, default=float(os.environ.get("PORT_G_BASKET_LOCK_R", 0.0)))
    args = p.parse_args()

    ACCOUNT_ID = args.account_id
    LABEL = args.label
    STATE_FILE = args.state_file
    RISK_PER_TRADE = args.risk
    BASKET_LOCK_R = args.basket_lock_r

    token = os.environ.get("OANDA_888_API_KEY", "").strip() if LABEL == "888" else ""
    if not token:
        token = os.environ.get("OANDA_777_API_KEY", "").strip() or os.environ.get("OANDA_API_KEY", "").strip()
    if not token:
        raise RuntimeError("Set OANDA API key env var")
    client = OandaClient(token)
    if args.once:
        run_cycle(client, dry_run=args.dry_run)
        return
    while True:
        try:
            run_cycle(client, dry_run=args.dry_run)
        except Exception as e:
            print(f"Cycle error: {e}", flush=True)
        time.sleep(300)


if __name__ == "__main__":
    main()
