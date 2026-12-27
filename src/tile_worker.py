"""
Multi-Account Zero-Hedge OANDA Demo Execution Worker
====================================================
Runs verified Zero-ML strategies across 6 OANDA demo accounts (111-666)
with strict per-account per-symbol Zero-Hedge, exact trailing-stop/BE/EOD-flat
trade management, and GBP/USD/EUR account-currency risk sizing.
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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "results", "worker_state.json")
NY_TZ = ZoneInfo("America/New_York")

INST_META = {
    "XAU_USD":    {"px_prec": 2, "units_prec": 1, "min_units": 0.10, "quote": "USD"},
    "NAS100_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
    "SPX500_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
    "XAG_USD":    {"px_prec": 4, "units_prec": 0, "min_units": 1.0,  "quote": "USD"},
}

# Engine definitions (100% parity with 5m-exact backtested rules)
ENGINES = {
    "XAU_5M_COMEX":  {"inst": "XAU_USD",    "tf": "M5",  "sl_m": 6.0, "tp_r": 0.0, "trail_m": 3.78,  "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_15M_LON":   {"inst": "XAU_USD",    "tf": "M15", "sl_m": 4.5, "tp_r": 0.0, "trail_m": 2.835, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_1H_SWEEP":  {"inst": "XAU_USD",    "tf": "H1",  "sl_m": 2.0, "tp_r": 2.5, "trail_m": 0.0,   "be": True,  "max_h": 12.0, "flat_ny": 16.50},
    "XAU_30M_PRE":   {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 0.0, "trail_m": 2.205, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_1H_PDH":    {"inst": "XAU_USD",    "tf": "H1",  "sl_m": 2.5, "tp_r": 0.0, "trail_m": 1.575, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_1H_VWAP":   {"inst": "XAU_USD",    "tf": "H1",  "sl_m": 2.5, "tp_r": 0.0, "trail_m": 1.575, "be": False, "max_h": 64.0, "flat_ny": None},
    "XAU_30M_D72":   {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 3.0, "trail_m": 0.0,   "be": False, "max_h": 48.0, "flat_ny": None},
    "NAS_30M_ED8":   {"inst": "NAS100_USD", "tf": "M30", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 7.0,  "flat_ny": 16.75},
    "NAS_15M_D144":  {"inst": "NAS100_USD", "tf": "M15", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 5.0,  "flat_ny": 16.75},
    "NAS_5M_ED144":  {"inst": "NAS100_USD", "tf": "M5",  "sl_m": 2.5, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 6.0,  "flat_ny": 16.75},
    "SPX_15M_D24":   {"inst": "SPX500_USD", "tf": "M15", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0,   "be": True,  "max_h": 10.0, "flat_ny": 16.75},
    "XAG_1H_ED24":   {"inst": "XAG_USD",    "tf": "H1",  "sl_m": 2.5, "tp_r": 0.0, "trail_m": 1.60,  "be": False, "max_h": 64.0, "flat_ny": None},
}

# Account portfolio assignments (24-91+ trades/month OOS, strict Zero-Hedge per asset)
ACCOUNT_PROFILES = {
    "111": {
        "name": "PORT_A_ALL_WEATHER_CORE",
        "risk": 0.005,
        "caps": {"XAU_USD": 5, "NAS100_USD": 4, "SPX500_USD": 4, "XAG_USD": 2},
        "engines": ["XAU_5M_COMEX", "XAU_15M_LON", "XAU_1H_SWEEP", "XAU_30M_PRE", "XAU_1H_PDH", "XAU_1H_VWAP", "NAS_30M_ED8", "SPX_15M_D24", "XAG_1H_ED24"],
    },
    "222": {
        "name": "PORT_B_FAST_PASS_BALANCED",
        "risk": 0.005,
        "caps": {"XAU_USD": 5, "NAS100_USD": 5, "SPX500_USD": 4, "XAG_USD": 2},
        "engines": ["XAU_5M_COMEX", "XAU_15M_LON", "XAU_1H_SWEEP", "XAU_30M_PRE", "XAU_1H_PDH", "XAU_1H_VWAP", "NAS_30M_ED8", "NAS_15M_D144", "SPX_15M_D24", "XAG_1H_ED24"],
    },
    "333": {
        "name": "PORT_C_TURBO_BURN_CHURN",
        "risk": 0.0035,
        "caps": {"XAU_USD": 6, "NAS100_USD": 6, "SPX500_USD": 4, "XAG_USD": 2},
        "engines": ["XAU_5M_COMEX", "XAU_15M_LON", "XAU_1H_SWEEP", "XAU_30M_PRE", "XAU_1H_PDH", "XAU_1H_VWAP", "XAU_30M_D72", "NAS_30M_ED8", "NAS_15M_D144", "NAS_5M_ED144", "SPX_15M_D24", "XAG_1H_ED24"],
    },
    "444": {
        "name": "GOLD_AW_V2_CAP5",
        "risk": 0.005,
        "caps": {"XAU_USD": 5},
        "engines": ["XAU_5M_COMEX", "XAU_15M_LON", "XAU_1H_SWEEP", "XAU_30M_PRE", "XAU_1H_PDH", "XAU_1H_VWAP"],
    },
    "555": {
        "name": "GOLD_HF_MAX_A",
        "risk": 0.005,
        "caps": {"XAU_USD": 5},
        "engines": ["XAU_5M_COMEX", "XAU_15M_LON", "XAU_1H_SWEEP", "XAU_30M_PRE", "XAU_30M_D72"],
    },
    "666": {
        "name": "PORT_D_METALS_PLUS_SPX",
        "risk": 0.005,
        "caps": {"XAU_USD": 5, "SPX500_USD": 4, "XAG_USD": 2},
        "engines": ["XAU_5M_COMEX", "XAU_15M_LON", "XAU_1H_SWEEP", "XAU_30M_PRE", "XAU_1H_PDH", "XAU_1H_VWAP", "SPX_15M_D24", "XAG_1H_ED24"],
    },
}


def _load_accounts() -> dict:
    raw_env = os.environ.get("OANDA_ACCOUNTS_JSON", "").strip()
    if raw_env:
        return json.loads(raw_env)
    loc_p = os.path.join(SCRIPT_DIR, "local_accounts.json")
    if os.path.exists(loc_p):
        with open(loc_p, "r", encoding="utf-8") as f:
            return json.load(f)
    raise RuntimeError("Set OANDA_ACCOUNTS_JSON or create local_accounts.json")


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

    def get_candles(self, inst: str, gran: str, count: int) -> pd.DataFrame:
        r = self.sess.get(f"{BASE_URL}/instruments/{inst}/candles", params={"granularity": gran, "count": count, "price": "M"}, timeout=20)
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


def compute_htf_dir(df_h1: pd.DataFrame, rule: str, h_add: int) -> pd.Series:
    htf = df_h1.resample(rule, label="left", closed="left").agg({"Close": "last"}).dropna()
    # drop last bar if incomplete relative to H1
    last_h1_end = df_h1.index[-1] + pd.Timedelta(hours=1)
    htf = htf[(htf.index + pd.Timedelta(hours=h_add)) <= last_h1_end]
    e50 = htf["Close"].ewm(span=50, adjust=False).mean()
    e200 = htf["Close"].ewm(span=200, adjust=False).mean()
    s = np.where((htf["Close"] > e50) & (e50 > e200), 1, np.where((htf["Close"] < e50) & (e50 < e200), -1, 0))
    return pd.Series(s, index=htf.index + pd.Timedelta(hours=h_add))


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
    # Fetch H1 for all 4 instruments (for HTF D1/H4 trends + 1H engines)
    h1_data = {
        "XAU_USD":    client.get_candles("XAU_USD", "H1", 5000),
        "NAS100_USD": client.get_candles("NAS100_USD", "H1", 5000),
        "SPX500_USD": client.get_candles("SPX500_USD", "H1", 5000),
        "XAG_USD":    client.get_candles("XAG_USD", "H1", 3000),
    }

    htf_trends = {}
    for sym, h1_df in h1_data.items():
        htf_trends[(sym, "D1")] = compute_htf_dir(h1_df, "1D", 24)
        htf_trends[(sym, "H4")] = compute_htf_dir(h1_df, "4h", 4)

    def get_trend(sym, tag, idx):
        return htf_trends[(sym, tag)].reindex(idx, method="ffill").fillna(0).to_numpy()

    # 1. XAU H1 Engines (XAU_1H_SWEEP, XAU_1H_PDH, XAU_1H_VWAP)
    dx1 = add_common_ind(h1_data["XAU_USD"].copy())
    dx1["dh24"] = dx1["High"].shift(1).rolling(24).max()
    dx1["dl24"] = dx1["Low"].shift(1).rolling(24).min()
    d = dx1["Close"].diff()
    dx1["rsi3"] = 100.0 - 100.0 / (1.0 + d.clip(lower=0).rolling(3).mean() / ((-d.clip(upper=0)).rolling(3).mean() + 1e-9))
    day_hi = dx1.groupby("rday")["High"].max().shift(1)
    day_lo = dx1.groupby("rday")["Low"].min().shift(1)
    dx1["pdh"] = dx1["rday"].map(day_hi)
    dx1["pdl"] = dx1["rday"].map(day_lo)
    tp = (dx1["High"] + dx1["Low"] + dx1["Close"]) / 3.0
    vol = dx1["Volume"].clip(lower=1.0)
    dx1["vwap"] = (tp * vol).groupby(dx1["rday"]).cumsum() / vol.groupby(dx1["rday"]).cumsum()
    dx1["h4_d"] = get_trend("XAU_USD", "H4", dx1.index)
    dx1["d1_d"] = get_trend("XAU_USD", "D1", dx1.index)
    dx1 = dx1.dropna()

    if len(dx1) >= 3:
        r, p = dx1.iloc[-1], dx1.iloc[-2]
        hr = float(r["ny_hr"])
        ts1 = str(dx1.index[-1])
        atr1 = float(r["atr14"])
        if 8.0 <= hr <= 13.0:
            if r["h4_d"] == 1 and r["Low"] < r["dl24"] and r["Close"] > r["dl24"] and r["Close"] > r["Open"]:
                sigs.append(("XAU_1H_SWEEP", 1, atr1, ts1, 60))
            elif r["h4_d"] == -1 and r["High"] > r["dh24"] and r["Close"] < r["dh24"] and r["Close"] < r["Open"]:
                sigs.append(("XAU_1H_SWEEP", -1, atr1, ts1, 60))
        if 7.0 <= hr <= 12.0:
            if r["d1_d"] == 1 and r["Close"] > r["pdh"] and p["Close"] <= p["pdh"]:
                sigs.append(("XAU_1H_PDH", 1, atr1, ts1, 60))
            elif r["d1_d"] == -1 and r["Close"] < r["pdl"] and p["Close"] >= p["pdl"]:
                sigs.append(("XAU_1H_PDH", -1, atr1, ts1, 60))
            if r["d1_d"] == 1 and r["Close"] > r["vwap"] and p["rsi3"] < 20.0 and r["Close"] > r["Open"]:
                sigs.append(("XAU_1H_VWAP", 1, atr1, ts1, 60))
            elif r["d1_d"] == -1 and r["Close"] < r["vwap"] and p["rsi3"] > 80.0 and r["Close"] < r["Open"]:
                sigs.append(("XAU_1H_VWAP", -1, atr1, ts1, 60))

    # 2. XAG H1 Engine (XAG_1H_ED24)
    dxg = add_common_ind(h1_data["XAG_USD"].copy())
    dxg["dh24"] = dxg["High"].shift(1).rolling(24).max()
    dxg["dl24"] = dxg["Low"].shift(1).rolling(24).min()
    dxg["er12"] = (dxg["Close"] - dxg["Close"].shift(12)).abs() / (dxg["Close"].diff().abs().rolling(12).sum() + 1e-9)
    dxg["h4_d"] = get_trend("XAG_USD", "H4", dxg.index)
    dxg = dxg.dropna()
    if len(dxg) >= 3:
        r, p = dxg.iloc[-1], dxg.iloc[-2]
        hr = float(r["ny_hr"])
        if any(abs(hr - x) < 0.05 for x in (23.0, 1.0, 7.0)) and r["er12"] >= 0.22:
            if r["h4_d"] == 1 and r["Close"] > r["dh24"] and p["Close"] <= p["dh24"]:
                sigs.append(("XAG_1H_ED24", 1, float(r["atr14"]), str(dxg.index[-1]), 60))
            elif r["h4_d"] == -1 and r["Close"] < r["dl24"] and p["Close"] >= p["dl24"]:
                sigs.append(("XAG_1H_ED24", -1, float(r["atr14"]), str(dxg.index[-1]), 60))

    # 3. XAU M30 (XAU_30M_PRE & XAU_30M_D72)
    dx30 = add_common_ind(client.get_candles("XAU_USD", "M30", 300))
    dx30["dh12"] = dx30["High"].shift(1).rolling(12).max()
    dx30["dl12"] = dx30["Low"].shift(1).rolling(12).min()
    dx30["dh72"] = dx30["High"].shift(1).rolling(72).max()
    dx30["dl72"] = dx30["Low"].shift(1).rolling(72).min()
    dx30["er12"] = (dx30["Close"] - dx30["Close"].shift(12)).abs() / (dx30["Close"].diff().abs().rolling(12).sum() + 1e-9)
    dx30["h4_d"] = get_trend("XAU_USD", "H4", dx30.index)
    dx30["d1_d"] = get_trend("XAU_USD", "D1", dx30.index)
    dx30 = dx30.dropna()
    if len(dx30) >= 3:
        r, p = dx30.iloc[-1], dx30.iloc[-2]
        hr = float(r["ny_hr"]); ts30 = str(dx30.index[-1]); atr30 = float(r["atr14"])
        if any(abs(hr - x) < 0.05 for x in (23.0, 1.0, 7.0)) and r["er12"] >= 0.25:
            if r["h4_d"] == 1 and r["Close"] > r["dh12"]:
                sigs.append(("XAU_30M_PRE", 1, atr30, ts30, 30))
            elif r["h4_d"] == -1 and r["Close"] < r["dl12"]:
                sigs.append(("XAU_30M_PRE", -1, atr30, ts30, 30))
        if not (16.75 <= hr <= 17.25):
            if r["d1_d"] == 1 and r["Close"] > r["dh72"] and p["Close"] <= p["dh72"]:
                sigs.append(("XAU_30M_D72", 1, atr30, ts30, 30))
            elif r["d1_d"] == -1 and r["Close"] < r["dl72"] and p["Close"] >= p["dl72"]:
                sigs.append(("XAU_30M_D72", -1, atr30, ts30, 30))

    # 4. XAU M15 (XAU_15M_LON) & M5 (XAU_5M_COMEX)
    dx15 = add_common_ind(client.get_candles("XAU_USD", "M15", 250))
    dx15["dh96"] = dx15["High"].shift(1).rolling(96).max()
    dx15["dl96"] = dx15["Low"].shift(1).rolling(96).min()
    dx15["er24"] = (dx15["Close"] - dx15["Close"].shift(24)).abs() / (dx15["Close"].diff().abs().rolling(24).sum() + 1e-9)
    dx15["d1_d"] = get_trend("XAU_USD", "D1", dx15.index)
    dx15 = dx15.dropna()
    if len(dx15) >= 3:
        r, p = dx15.iloc[-1], dx15.iloc[-2]
        if 2.0 <= float(r["ny_hr"]) <= 5.0 and r["er24"] >= 0.22:
            if r["d1_d"] == 1 and r["Close"] > r["dh96"] and p["Close"] <= p["dh96"]:
                sigs.append(("XAU_15M_LON", 1, float(r["atr14"]), str(dx15.index[-1]), 15))
            elif r["d1_d"] == -1 and r["Close"] < r["dl96"] and p["Close"] >= p["dl96"]:
                sigs.append(("XAU_15M_LON", -1, float(r["atr14"]), str(dx15.index[-1]), 15))

    dx5 = add_common_ind(client.get_candles("XAU_USD", "M5", 500))
    dx5["dh288"] = dx5["High"].shift(1).rolling(288).max()
    dx5["dl288"] = dx5["Low"].shift(1).rolling(288).min()
    dx5["er72"] = (dx5["Close"] - dx5["Close"].shift(72)).abs() / (dx5["Close"].diff().abs().rolling(72).sum() + 1e-9)
    dx5["d1_d"] = get_trend("XAU_USD", "D1", dx5.index)
    dx5 = dx5.dropna()
    if len(dx5) >= 3:
        r, p = dx5.iloc[-1], dx5.iloc[-2]
        if 7.0 <= float(r["ny_hr"]) <= 11.5 and r["er72"] >= 0.22:
            if r["d1_d"] == 1 and r["Close"] > r["dh288"] and p["Close"] <= p["dh288"]:
                sigs.append(("XAU_5M_COMEX", 1, float(r["atr14"]), str(dx5.index[-1]), 5))
            elif r["d1_d"] == -1 and r["Close"] < r["dl288"] and p["Close"] >= p["dl288"]:
                sigs.append(("XAU_5M_COMEX", -1, float(r["atr14"]), str(dx5.index[-1]), 5))

    # 5. NAS100 & SPX500 Intraday NY Engines
    dn30 = add_common_ind(client.get_candles("NAS100_USD", "M30", 150))
    dn30["dh8"] = dn30["High"].shift(1).rolling(8).max()
    dn30["dl8"] = dn30["Low"].shift(1).rolling(8).min()
    dn30["er20"] = (dn30["Close"] - dn30["Close"].shift(20)).abs() / (dn30["Close"].diff().abs().rolling(20).sum() + 1e-9)
    dn30["h4_d"] = get_trend("NAS100_USD", "H4", dn30.index)
    dn30 = dn30.dropna()
    if len(dn30) >= 3:
        r, p = dn30.iloc[-1], dn30.iloc[-2]
        hr = float(r["ny_hr"])
        if ((9.5 <= hr <= 11.75) or (13.5 <= hr <= 15.75)) and r["er20"] >= 0.20:
            if r["h4_d"] == 1 and r["Close"] > r["dh8"] and p["Close"] <= p["dh8"]:
                sigs.append(("NAS_30M_ED8", 1, float(r["atr14"]), str(dn30.index[-1]), 30))
            elif r["h4_d"] == -1 and r["Close"] < r["dl8"] and p["Close"] >= p["dl8"]:
                sigs.append(("NAS_30M_ED8", -1, float(r["atr14"]), str(dn30.index[-1]), 30))

    dn15 = add_common_ind(client.get_candles("NAS100_USD", "M15", 300))
    dn15["dh144"] = dn15["High"].shift(1).rolling(144).max()
    dn15["dl144"] = dn15["Low"].shift(1).rolling(144).min()
    dn15["d1_d"] = get_trend("NAS100_USD", "D1", dn15.index)
    dn15 = dn15.dropna()
    if len(dn15) >= 3:
        r, p = dn15.iloc[-1], dn15.iloc[-2]
        if 9.5 <= float(r["ny_hr"]) <= 11.75:
            if r["d1_d"] == 1 and r["Close"] > r["dh144"] and p["Close"] <= p["dh144"]:
                sigs.append(("NAS_15M_D144", 1, float(r["atr14"]), str(dn15.index[-1]), 15))
            elif r["d1_d"] == -1 and r["Close"] < r["dl144"] and p["Close"] >= p["dl144"]:
                sigs.append(("NAS_15M_D144", -1, float(r["atr14"]), str(dn15.index[-1]), 15))

    dn5 = add_common_ind(client.get_candles("NAS100_USD", "M5", 300))
    dn5["dh144"] = dn5["High"].shift(1).rolling(144).max()
    dn5["dl144"] = dn5["Low"].shift(1).rolling(144).min()
    dn5["er48"] = (dn5["Close"] - dn5["Close"].shift(48)).abs() / (dn5["Close"].diff().abs().rolling(48).sum() + 1e-9)
    dn5["h4_d"] = get_trend("NAS100_USD", "H4", dn5.index)
    dn5 = dn5.dropna()
    if len(dn5) >= 3:
        r, p = dn5.iloc[-1], dn5.iloc[-2]
        if 9.5 <= float(r["ny_hr"]) <= 15.75 and r["er48"] >= 0.20:
            if r["h4_d"] == 1 and r["Close"] > r["dh144"] and p["Close"] <= p["dh144"]:
                sigs.append(("NAS_5M_ED144", 1, float(r["atr14"]), str(dn5.index[-1]), 5))
            elif r["h4_d"] == -1 and r["Close"] < r["dl144"] and p["Close"] >= p["dl144"]:
                sigs.append(("NAS_5M_ED144", -1, float(r["atr14"]), str(dn5.index[-1]), 5))

    ds15 = add_common_ind(client.get_candles("SPX500_USD", "M15", 250))
    ds15["dh96"] = ds15["High"].shift(1).rolling(96).max()
    ds15["dl96"] = ds15["Low"].shift(1).rolling(96).min()
    ds15["d1_d"] = get_trend("SPX500_USD", "D1", ds15.index)
    ds15 = ds15.dropna()
    if len(ds15) >= 3:
        r, p = ds15.iloc[-1], ds15.iloc[-2]
        if 9.5 <= float(r["ny_hr"]) <= 11.75:
            if r["d1_d"] == 1 and r["Close"] > r["dh96"] and p["Close"] <= p["dh96"]:
                sigs.append(("SPX_15M_D24", 1, float(r["atr14"]), str(ds15.index[-1]), 15))
            elif r["d1_d"] == -1 and r["Close"] < r["dl96"] and p["Close"] >= p["dl96"]:
                sigs.append(("SPX_15M_D24", -1, float(r["atr14"]), str(ds15.index[-1]), 15))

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
    accounts = _load_accounts()
    state = load_state()
    now_utc = pd.Timestamp.now(tz="UTC")
    now_ny = now_utc.tz_convert(NY_TZ)
    ny_hr = now_ny.hour + now_ny.minute / 60.0

    ref_aid = next(iter(accounts.values()))
    prices = client.get_prices(ref_aid, ["XAU_USD", "NAS100_USD", "SPX500_USD", "XAG_USD", "GBP_USD", "EUR_USD"])
    print(f"[{now_ny.strftime('%Y-%m-%d %H:%M ET')}] XAU={prices['XAU_USD']['mid']:.2f} NAS={prices['NAS100_USD']['mid']:.1f} SPX={prices['SPX500_USD']['mid']:.1f} XAG={prices['XAG_USD']['mid']:.4f}", flush=True)

    summaries = {}
    trades_by_acc = {}
    for acc_key, aid in accounts.items():
        summaries[acc_key] = client.get_summary(aid)
        open_tr = client.get_open_trades(aid)
        trades_by_acc[acc_key] = open_tr
        bal = float(summaries[acc_key]["balance"])
        ccy = summaries[acc_key]["currency"]
        prof = ACCOUNT_PROFILES[acc_key]["name"]
        print(f"  Account {acc_key} ({prof}) | Bal={ccy} {bal:,.2f} | Open={len(open_tr)}", flush=True)

        # Manage open trades (EOD Flat, MaxHold, BE, Trailing Stop)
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
                atr_est = sl_d / spec["sl_m"] if spec else sl_d / 3.0
                meta = {
                    "sl_dist": sl_d,
                    "atr": atr_est,
                    "best_px": entry,
                    "max_h": spec["max_h"] if spec else 48.0,
                    "trail_m": spec["trail_m"] if spec else 0.0,
                    "be": spec["be"] if spec else False,
                    "be_done": False,
                    "flat_ny": spec["flat_ny"] if spec else None,
                }
                state["trades"][tid] = meta

            px = prices[inst]["bid"] if side == 1 else prices[inst]["ask"]
            sl_d = meta["sl_dist"]
            r_now = ((px - entry) / sl_d) if side == 1 else ((entry - px) / sl_d)
            age_h = (now_utc - pd.Timestamp(tr["openTime"])).total_seconds() / 3600.0
            meta["best_px"] = max(meta["best_px"], px) if side == 1 else min(meta["best_px"], px)

            if meta["flat_ny"] is not None and ny_hr >= meta["flat_ny"] and ny_hr < 17.25:
                print(f"    -> [{acc_key}] EOD Flat ({meta['flat_ny']:.2f} ET) closing {tag} ({tid})", flush=True)
                if not dry_run:
                    client.close_trade(aid, tid)
            elif age_h >= meta["max_h"]:
                print(f"    -> [{acc_key}] MaxHold ({meta['max_h']}h) closing {tag} ({tid})", flush=True)
                if not dry_run:
                    client.close_trade(aid, tid)
            elif meta["trail_m"] > 0.0:
                best_ex = (meta["best_px"] - entry) if side == 1 else (entry - meta["best_px"])
                if best_ex >= 1.5 * sl_d:
                    cand_sl = meta["best_px"] - side * meta["trail_m"] * meta["atr"]
                    if (side == 1 and cand_sl > cur_sl + 1e-5) or (side == -1 and cand_sl < cur_sl - 1e-5):
                        print(f"    -> [{acc_key}] Trail SL {tag} ({tid}): {cur_sl:.3f} -> {cand_sl:.3f}", flush=True)
                        if not dry_run:
                            client.move_sl(aid, tid, inst, cand_sl)
            elif meta["be"] and (not meta["be_done"]) and r_now >= 1.0:
                new_sl = entry + side * 0.05 * sl_d
                if (side == 1 and new_sl > cur_sl) or (side == -1 and new_sl < cur_sl):
                    print(f"    -> [{acc_key}] BE (+0.05R) {tag} ({tid}): {cur_sl:.3f} -> {new_sl:.3f}", flush=True)
                    if not dry_run:
                        client.move_sl(aid, tid, inst, new_sl)
                        meta["be_done"] = True

    sigs = eval_all_signals(client)
    print(f"  Evaluated signals on closed bars: {len(sigs)} active", flush=True)

    for tag, side, atr_val, bar_ts, tf_min in sigs:
        spec = ENGINES[tag]
        inst = spec["inst"]
        bar_dt = pd.Timestamp(bar_ts)
        close_dt = bar_dt + pd.Timedelta(minutes=tf_min)
        age_sec = (now_utc - close_dt).total_seconds()
        if age_sec > max(900, tf_min * 60):
            continue

        sl_d = spec["sl_m"] * atr_val
        if sl_d <= 0 or sl_d < 0.0003 * prices[inst]["mid"]:
            continue

        for acc_key, aid in accounts.items():
            prof = ACCOUNT_PROFILES[acc_key]
            if tag not in prof["engines"]:
                continue
            dedup_key = f"{acc_key}:{tag}"
            if state["last_bar"].get(dedup_key) == bar_ts:
                continue

            # Strict Per-Account Per-Symbol Zero-Hedge + Cap Check
            open_inst = [tr for tr in trades_by_acc[acc_key] if tr["instrument"] == inst]
            opp = any((1 if float(tr["currentUnits"]) > 0 else -1) != side for tr in open_inst)
            if opp:
                print(f"  SKIP [{acc_key}:{tag}] ZERO-HEDGE block on {inst}", flush=True)
                state["last_bar"][dedup_key] = bar_ts
                continue
            if len(open_inst) >= prof["caps"].get(inst, 3):
                print(f"  SKIP [{acc_key}:{tag}] Cap ({prof['caps'][inst]}) reached on {inst}", flush=True)
                state["last_bar"][dedup_key] = bar_ts
                continue

            acct_ccy = summaries[acc_key]["currency"]
            bal = float(summaries[acc_key]["balance"])
            meta = INST_META[inst]
            fx_mult = quote_to_account_fx(meta["quote"], acct_ccy, prices)
            units_abs = max(meta["min_units"], round((bal * prof["risk"]) / (sl_d * fx_mult), meta["units_prec"]))
            units = units_abs * side
            px = prices[inst]["ask"] if side == 1 else prices[inst]["bid"]
            sl_px = px - side * sl_d
            tp_px = (px + side * spec["tp_r"] * sl_d) if spec["tp_r"] > 0 else None

            tp_str = f"{tp_px:.{meta['px_prec']}f}" if tp_px is not None else "TRAIL"
            print(f"  SIGNAL [{acc_key}:{tag}] {inst} {'BUY' if side==1 else 'SELL'} {units_abs} @ ~{px:.{meta['px_prec']}f} | SL={sl_px:.{meta['px_prec']}f} | TP={tp_str}", flush=True)
            if not dry_run:
                try:
                    res = client.place_order(aid, inst, units, sl_px, tp_px, tag)
                    tid = res.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
                    if tid:
                        state["trades"][tid] = {
                            "sl_dist": sl_d, "atr": atr_val, "best_px": px,
                            "max_h": spec["max_h"], "trail_m": spec["trail_m"],
                            "be": spec["be"], "be_done": False, "flat_ny": spec["flat_ny"],
                        }
                        trades_by_acc[acc_key].append({"id": tid, "instrument": inst, "currentUnits": str(units)})
                    state["last_bar"][dedup_key] = bar_ts
                except Exception as e:
                    print(f"  [WARN] place_order failed ({acc_key}:{tag}): {e}", flush=True)

    if not dry_run:
        save_state(state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    token = os.environ.get("OANDA_API_KEY", "").strip()
    if not token:
        raise RuntimeError("Set OANDA_API_KEY")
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
