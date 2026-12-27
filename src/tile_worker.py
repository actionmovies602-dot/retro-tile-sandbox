"""
Multi-Account OANDA Demo Execution Worker (1 Pure Engine Per Asset Per Account)
=============================================================================
Each account (111-666) runs at most ONE verified strategy per symbol so no two
engines ever block or interfere with each other, enabling pure live edge tracking
at 27-82 trades/month.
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
    "XAU_USD":    {"px_prec": 3, "units_prec": 1, "min_units": 0.10, "quote": "USD"},
    "NAS100_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
    "SPX500_USD": {"px_prec": 1, "units_prec": 2, "min_units": 0.01, "quote": "USD"},
}

ENGINES = {
    # Gold (XAU_USD) High-Frequency & Top Verified Engines
    "XAU_15M_ED18H": {"inst": "XAU_USD",    "tf": "M15", "sl_m": 4.5, "tp_r": 3.0, "trail_m": 0.0, "be": False, "max_h": 36.0, "flat_ny": None},
    "XAU_15M_ED12H": {"inst": "XAU_USD",    "tf": "M15", "sl_m": 4.5, "tp_r": 3.0, "trail_m": 0.0, "be": False, "max_h": 36.0, "flat_ny": None},
    "XAU_30M_ED6H":  {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 3.0, "trail_m": 0.0, "be": False, "max_h": 48.0, "flat_ny": None},
    "XAU_5M_ED18H":  {"inst": "XAU_USD",    "tf": "M5",  "sl_m": 6.0, "tp_r": 3.0, "trail_m": 0.0, "be": False, "max_h": 48.0, "flat_ny": None},
    "XAU_30M_D72":   {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 3.0, "trail_m": 0.0, "be": False, "max_h": 48.0, "flat_ny": None},
    "XAU_30M_D36":   {"inst": "XAU_USD",    "tf": "M30", "sl_m": 3.5, "tp_r": 3.5, "trail_m": 0.0, "be": False, "max_h": 64.0, "flat_ny": None},
    # NAS100 & SPX500 Verified Engines
    "NAS_30M_ED8":   {"inst": "NAS100_USD", "tf": "M30", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0, "be": True,  "max_h": 7.0,  "flat_ny": 16.75},
    "NAS_15M_D144":  {"inst": "NAS100_USD", "tf": "M15", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0, "be": True,  "max_h": 5.0,  "flat_ny": 16.75},
    "NAS_5M_ED144":  {"inst": "NAS100_USD", "tf": "M5",  "sl_m": 2.5, "tp_r": 3.0, "trail_m": 0.0, "be": True,  "max_h": 6.0,  "flat_ny": 16.75},
    "NAS_5M_ED288":  {"inst": "NAS100_USD", "tf": "M5",  "sl_m": 2.5, "tp_r": 3.0, "trail_m": 0.0, "be": True,  "max_h": 6.0,  "flat_ny": 16.75},
    "SPX_15M_D24":   {"inst": "SPX500_USD", "tf": "M15", "sl_m": 2.0, "tp_r": 3.0, "trail_m": 0.0, "be": True,  "max_h": 10.0, "flat_ny": 16.75},
}

# 1 Pure Strategy Per Asset Per Account (Zero cross-engine interference, 27-82 trades/mo)
ACCOUNT_PROFILES = {
    "111": {
        "name": "PURE_XAU_15M_ED18H_38PM",
        "risk": 0.005,
        "caps": {"XAU_USD": 6},
        "engines": ["XAU_15M_ED18H"],
    },
    "222": {
        "name": "PURE_XAU_30M_ED6H_33PM",
        "risk": 0.005,
        "caps": {"XAU_USD": 5},
        "engines": ["XAU_30M_ED6H"],
    },
    "333": {
        "name": "HF_XAU15_NAS5_SPX15_82PM",
        "risk": 0.0035,
        "caps": {"XAU_USD": 6, "NAS100_USD": 4, "SPX500_USD": 4},
        "engines": ["XAU_15M_ED12H", "NAS_5M_ED144", "SPX_15M_D24"],
    },
    "444": {
        "name": "HF_XAU5M_NAS30M_62PM",
        "risk": 0.005,
        "caps": {"XAU_USD": 6, "NAS100_USD": 4},
        "engines": ["XAU_5M_ED18H", "NAS_30M_ED8"],
    },
    "555": {
        "name": "TOP_PF_XAU30_D72_NAS5_ED288_33PM",
        "risk": 0.005,
        "caps": {"XAU_USD": 3, "NAS100_USD": 3},
        "engines": ["XAU_30M_D72", "NAS_5M_ED288"],
    },
    "666": {
        "name": "UNIVERSAL_18Y_XAU30_D36_NAS15_28PM",
        "risk": 0.005,
        "caps": {"XAU_USD": 3, "NAS100_USD": 4},
        "engines": ["XAU_30M_D36", "NAS_15M_D144"],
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
        out = pd.concat(chunks).sort_index()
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


def compute_htf_dir(df_h1: pd.DataFrame, rule: str, h_add: int) -> pd.Series:
    htf = df_h1.resample(rule, label="left", closed="left").agg({"Close": "last"}).dropna()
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
    return df


def eval_all_signals(client: OandaClient) -> list:
    sigs = []
    h1_data = {
        "XAU_USD":    client.get_candles_deep_h1("XAU_USD", pages=2),
        "NAS100_USD": client.get_candles_deep_h1("NAS100_USD", pages=2),
        "SPX500_USD": client.get_candles_deep_h1("SPX500_USD", pages=2),
    }

    htf_trends = {}
    for sym, h1_df in h1_data.items():
        htf_trends[(sym, "D1")] = compute_htf_dir(h1_df, "1D", 24)
        htf_trends[(sym, "H4")] = compute_htf_dir(h1_df, "4h", 4)

    def get_trend(sym, tag, idx):
        return htf_trends[(sym, tag)].reindex(idx, method="ffill").fillna(0).to_numpy()

    # 1. XAU M30 (XAU_30M_ED6H, XAU_30M_D72, XAU_30M_D36)
    dx30 = add_common_ind(client.get_candles("XAU_USD", "M30", 300))
    for n in (12, 36, 72):
        dx30[f"dh{n}"] = dx30["High"].shift(1).rolling(n).max()
        dx30[f"dl{n}"] = dx30["Low"].shift(1).rolling(n).min()
    dx30["er24"] = (dx30["Close"] - dx30["Close"].shift(24)).abs() / (dx30["Close"].diff().abs().rolling(24).sum() + 1e-9)
    dx30["d1_d"] = get_trend("XAU_USD", "D1", dx30.index)
    dx30 = dx30.dropna()
    if len(dx30) >= 3:
        r, p = dx30.iloc[-1], dx30.iloc[-2]
        hr = float(r["ny_hr"]); ts30 = str(dx30.index[-1]); atr30 = float(r["atr14"])
        if not (16.75 <= hr <= 17.25):
            if r["er24"] >= 0.18:
                if r["d1_d"] == 1 and r["Close"] > r["dh12"] and p["Close"] <= p["dh12"]:
                    sigs.append(("XAU_30M_ED6H", 1, atr30, ts30, 30))
                elif r["d1_d"] == -1 and r["Close"] < r["dl12"] and p["Close"] >= p["dl12"]:
                    sigs.append(("XAU_30M_ED6H", -1, atr30, ts30, 30))
            for n, tag in [(72, "XAU_30M_D72"), (36, "XAU_30M_D36")]:
                if r["d1_d"] == 1 and r["Close"] > r[f"dh{n}"] and p["Close"] <= p[f"dh{n}"]:
                    sigs.append((tag, 1, atr30, ts30, 30))
                elif r["d1_d"] == -1 and r["Close"] < r[f"dl{n}"] and p["Close"] >= p[f"dl{n}"]:
                    sigs.append((tag, -1, atr30, ts30, 30))

    # 2. XAU M15 (XAU_15M_ED18H, XAU_15M_ED12H)
    dx15 = add_common_ind(client.get_candles("XAU_USD", "M15", 250))
    for n in (48, 72):
        dx15[f"dh{n}"] = dx15["High"].shift(1).rolling(n).max()
        dx15[f"dl{n}"] = dx15["Low"].shift(1).rolling(n).min()
    dx15["er24"] = (dx15["Close"] - dx15["Close"].shift(24)).abs() / (dx15["Close"].diff().abs().rolling(24).sum() + 1e-9)
    dx15["d1_d"] = get_trend("XAU_USD", "D1", dx15.index)
    dx15 = dx15.dropna()
    if len(dx15) >= 3:
        r, p = dx15.iloc[-1], dx15.iloc[-2]
        hr = float(r["ny_hr"]); ts15 = str(dx15.index[-1]); atr15 = float(r["atr14"])
        if not (16.75 <= hr <= 17.25) and r["er24"] >= 0.18:
            for n, tag in [(72, "XAU_15M_ED18H"), (48, "XAU_15M_ED12H")]:
                if r["d1_d"] == 1 and r["Close"] > r[f"dh{n}"] and p["Close"] <= p[f"dh{n}"]:
                    sigs.append((tag, 1, atr15, ts15, 15))
                elif r["d1_d"] == -1 and r["Close"] < r[f"dl{n}"] and p["Close"] >= p[f"dl{n}"]:
                    sigs.append((tag, -1, atr15, ts15, 15))

    # 3. XAU M5 (XAU_5M_ED18H)
    dx5 = add_common_ind(client.get_candles("XAU_USD", "M5", 400))
    dx5["dh216"] = dx5["High"].shift(1).rolling(216).max()
    dx5["dl216"] = dx5["Low"].shift(1).rolling(216).min()
    dx5["er24"] = (dx5["Close"] - dx5["Close"].shift(24)).abs() / (dx5["Close"].diff().abs().rolling(24).sum() + 1e-9)
    dx5["d1_d"] = get_trend("XAU_USD", "D1", dx5.index)
    dx5 = dx5.dropna()
    if len(dx5) >= 4:
        for k_off in (-2, -1):
            r, p = dx5.iloc[k_off], dx5.iloc[k_off - 1]
            if not (16.75 <= float(r["ny_hr"]) <= 17.25) and r["er24"] >= 0.18:
                if r["d1_d"] == 1 and r["Close"] > r["dh216"] and p["Close"] <= p["dh216"]:
                    sigs.append(("XAU_5M_ED18H", 1, float(r["atr14"]), str(dx5.index[k_off]), 5))
                elif r["d1_d"] == -1 and r["Close"] < r["dl216"] and p["Close"] >= p["dl216"]:
                    sigs.append(("XAU_5M_ED18H", -1, float(r["atr14"]), str(dx5.index[k_off]), 5))

    # 4. NAS100 & SPX500 Intraday NY Engines
    dn30 = add_common_ind(client.get_candles("NAS100_USD", "M30", 150))
    dn30["dh8"] = dn30["High"].shift(1).rolling(8).max()
    dn30["dl8"] = dn30["Low"].shift(1).rolling(8).min()
    dn30["er20"] = (dn30["Close"] - dn30["Close"].shift(20)).abs() / (dn30["Close"].diff().abs().rolling(20).sum() + 1e-9)
    dn30["h4_d"] = get_trend("NAS100_USD", "H4", dn30.index)
    dn30 = dn30.dropna()
    if len(dn30) >= 3:
        r, p = dn30.iloc[-1], dn30.iloc[-2]
        hr = float(r["ny_hr"])
        if ((9.5 <= hr < 11.75) or (13.5 <= hr < 15.75)) and r["er20"] >= 0.20:
            if r["h4_d"] == 1 and r["Close"] > r["dh8"]:
                sigs.append(("NAS_30M_ED8", 1, float(r["atr14"]), str(dn30.index[-1]), 30))
            elif r["h4_d"] == -1 and r["Close"] < r["dl8"]:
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

    dn5 = add_common_ind(client.get_candles("NAS100_USD", "M5", 500))
    dn5["dh144"] = dn5["High"].shift(1).rolling(144).max()
    dn5["dl144"] = dn5["Low"].shift(1).rolling(144).min()
    dn5["dh288"] = dn5["High"].shift(1).rolling(288).max()
    dn5["dl288"] = dn5["Low"].shift(1).rolling(288).min()
    dn5["er48"] = (dn5["Close"] - dn5["Close"].shift(48)).abs() / (dn5["Close"].diff().abs().rolling(48).sum() + 1e-9)
    dn5["h4_d"] = get_trend("NAS100_USD", "H4", dn5.index)
    dn5 = dn5.dropna()
    if len(dn5) >= 4:
        for k_off in (-2, -1):
            r, p = dn5.iloc[k_off], dn5.iloc[k_off - 1]
            ts5 = str(dn5.index[k_off]); atr5 = float(r["atr14"])
            if 9.5 <= float(r["ny_hr"]) <= 15.75 and r["er48"] >= 0.20:
                for n, tag in [(144, "NAS_5M_ED144"), (288, "NAS_5M_ED288")]:
                    if r["h4_d"] == 1 and r["Close"] > r[f"dh{n}"] and p["Close"] <= p[f"dh{n}"]:
                        sigs.append((tag, 1, atr5, ts5, 5))
                    elif r["h4_d"] == -1 and r["Close"] < r[f"dl{n}"] and p["Close"] >= p[f"dl{n}"]:
                        sigs.append((tag, -1, atr5, ts5, 5))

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
    prices = client.get_prices(ref_aid, ["XAU_USD", "NAS100_USD", "SPX500_USD", "GBP_USD", "EUR_USD"])
    print(f"[{now_ny.strftime('%Y-%m-%d %H:%M ET')}] XAU={prices['XAU_USD']['mid']:.2f} NAS={prices['NAS100_USD']['mid']:.1f} SPX={prices['SPX500_USD']['mid']:.1f}", flush=True)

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
                meta = {
                    "sl_dist": sl_d,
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

            if meta["flat_ny"] is not None and ny_hr >= meta["flat_ny"] and ny_hr < 17.25:
                print(f"    -> [{acc_key}] EOD Flat ({meta['flat_ny']:.2f} ET) closing {tag} ({tid})", flush=True)
                if not dry_run:
                    try:
                        client.close_trade(aid, tid)
                    except Exception as e:
                        print(f"    [WARN] close_trade EOD failed ({acc_key}:{tag}): {e}", flush=True)
            elif age_h >= meta["max_h"]:
                print(f"    -> [{acc_key}] MaxHold ({meta['max_h']}h) closing {tag} ({tid})", flush=True)
                if not dry_run:
                    try:
                        client.close_trade(aid, tid)
                    except Exception as e:
                        print(f"    [WARN] close_trade MaxHold failed ({acc_key}:{tag}): {e}", flush=True)
            elif meta["be"] and (not meta["be_done"]) and r_now >= 1.0:
                new_sl = entry + side * 0.05 * sl_d
                if (side == 1 and new_sl > cur_sl) or (side == -1 and new_sl < cur_sl):
                    print(f"    -> [{acc_key}] BE (+0.05R) {tag} ({tid}): {cur_sl:.3f} -> {new_sl:.3f}", flush=True)
                    if not dry_run:
                        try:
                            client.move_sl(aid, tid, inst, new_sl)
                            meta["be_done"] = True
                        except Exception as e:
                            print(f"    [WARN] move_sl BE failed ({acc_key}:{tag}): {e}", flush=True)

    sigs = eval_all_signals(client)
    print(f"  Evaluated signals on closed bars: {len(sigs)} active", flush=True)

    for tag, side, atr_val, bar_ts, tf_min in sigs:
        spec = ENGINES[tag]
        inst = spec["inst"]
        bar_dt = pd.Timestamp(bar_ts)
        close_dt = bar_dt + pd.Timedelta(minutes=tf_min)
        if (now_utc - close_dt).total_seconds() > max(900, tf_min * 60):
            continue

        min_sl_pct = 0.0005 if tag in ("XAU_30M_D72", "XAU_30M_D36") else 0.0003
        sl_d = spec["sl_m"] * atr_val
        if sl_d <= 0 or sl_d < min_sl_pct * prices[inst]["mid"]:
            continue

        for acc_key, aid in accounts.items():
            prof = ACCOUNT_PROFILES[acc_key]
            if tag not in prof["engines"]:
                continue
            dedup_key = f"{acc_key}:{tag}"
            prev_ts = state["last_bar"].get(dedup_key)
            if prev_ts and bar_ts <= prev_ts:
                continue

            open_inst = [tr for tr in trades_by_acc[acc_key] if tr["instrument"] == inst]
            opp = any((1 if float(tr["currentUnits"]) > 0 else -1) != side for tr in open_inst)
            if opp:
                print(f"  SKIP [{acc_key}:{tag}] Zero-hedge opposite position open on {inst}", flush=True)
                state["last_bar"][dedup_key] = bar_ts
                continue

            open_same = [
                tr for tr in open_inst
                if (1 if float(tr["currentUnits"]) > 0 else -1) == side
            ]
            if len(open_same) >= prof["caps"].get(inst, 4):
                print(f"  SKIP [{acc_key}:{tag}] Same-dir cap ({prof['caps'][inst]}) reached on {inst}", flush=True)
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
            tp_px = px + side * spec["tp_r"] * sl_d
            tp_str = f"{tp_px:.{meta['px_prec']}f}"
            print(f"  SIGNAL [{acc_key}:{tag}] {inst} {'BUY' if side==1 else 'SELL'} {units_abs} @ ~{px:.{meta['px_prec']}f} | SL={sl_px:.{meta['px_prec']}f} | TP={tp_str}", flush=True)
            if not dry_run:
                try:
                    res = client.place_order(aid, inst, units, sl_px, tp_px, tag)
                    tid = res.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
                    if tid:
                        state["trades"][tid] = {
                            "sl_dist": sl_d, "max_h": spec["max_h"],
                            "be": spec["be"], "be_done": False, "flat_ny": spec["flat_ny"],
                        }
                        trades_by_acc[acc_key].append({"id": tid, "instrument": inst, "currentUnits": str(units)})
                    state["last_bar"][dedup_key] = bar_ts
                except Exception as e:
                    print(f"  [WARN] place_order failed ({acc_key}:{tag}): {e}", flush=True)

    if not dry_run:
        # Prune closed trade IDs from state so worker_state.json stays compact
        open_ids = {tr["id"] for trs in trades_by_acc.values() for tr in trs}
        state["trades"] = {tid: m for tid, m in state["trades"].items() if tid in open_ids}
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
