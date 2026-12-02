"""
1-Month Live Forward-Test Auto-Trader (OANDA Practice / Demo v20 API)
=====================================================================
Runs all 5 verified engines across XAU_USD and NAS100_USD:
  1. XAU_8H_Regime   (Base 0.6% | SL 1.6*ATR | BE @ 1R -> TP 2.5R | MaxHold 18 bars)
  2. XAU_3H_Regime   (Base 0.4% | SL 1.6*ATR | BE @ 1R -> TP 2.5R | MaxHold 24 bars)
  3. XAU_6H_Donchian (Base 0.5% | SL 2.5*ATR | BE @ 1R -> TP 2.5R | MaxHold 18 bars)
  4. NAS_3H_Regime   (Base 0.5% | SL 2.0*ATR | BE @ 1R -> TP 2.5R | MaxHold 24 bars)
  5. NAS_8H_Donchian (Base 0.5% | SL 2.5*ATR | BE @ 1R -> TP 2.5R | MaxHold 18 bars)

Usage:
  1. Dry-run (check live signals & account, NO orders placed):
     $env:OANDA_API_KEY="YOUR_KEY"
     python prop_firm_lab/oanda_demo_autotrader.py --once --dry-run

  2. Live Demo Loop (executes on OANDA Practice Demo, manages BE & MaxHold every 5 mins):
     $env:OANDA_API_KEY="YOUR_KEY"
     python prop_firm_lab/oanda_demo_autotrader.py --scale 2.5
"""

import argparse
import json
import os
import time
import requests
import pandas as pd
import numpy as np

def build_tf_features(raw_mf: pd.DataFrame, tf_rule: str) -> pd.DataFrame:
    tf_hours = int(tf_rule.replace("h", ""))
    last_h1_close = raw_mf.index[-1] + pd.Timedelta(hours=1)
    df = raw_mf.resample(tf_rule).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    # Keep only completed HTF bars so we never trigger on a half-formed 3H/6H/8H bar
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

BASE_URL = "https://api-fxpractice.oanda.com/v3"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "results", "oanda_demo_state.json")


class OandaClient:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        r = self.s.get(f"{BASE_URL}/accounts", timeout=10)
        r.raise_for_status()
        self.account_id = r.json()["accounts"][0]["id"]

    def get_balance(self) -> float:
        r = self.s.get(f"{BASE_URL}/accounts/{self.account_id}/summary", timeout=10)
        r.raise_for_status()
        return float(r.json()["account"]["balance"])

    def get_open_trades(self):
        r = self.s.get(f"{BASE_URL}/accounts/{self.account_id}/openTrades", timeout=10)
        r.raise_for_status()
        return r.json().get("trades", [])

    def get_candles(self, instrument: str, granularity="H1", count=4000) -> pd.DataFrame:
        r = self.s.get(
            f"{BASE_URL}/instruments/{instrument}/candles",
            params={"granularity": granularity, "count": count, "price": "M"},
            timeout=15,
        )
        r.raise_for_status()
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

    def get_prices(self, instruments: str = "XAU_USD,NAS100_USD") -> dict:
        r = self.s.get(
            f"{BASE_URL}/accounts/{self.account_id}/pricing",
            params={"instruments": instruments},
            timeout=10,
        )
        r.raise_for_status()
        out = {}
        for p in r.json().get("prices", []):
            bid = float(p["bids"][0]["price"])
            ask = float(p["asks"][0]["price"])
            out[p["instrument"]] = {"bid": bid, "ask": ask, "mid": 0.5 * (bid + ask)}
        return out

    def place_order(self, instrument: str, units: int, sl_price: float, tp_price: float, tag: str):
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
            }
        }
        r = self.s.post(f"{BASE_URL}/accounts/{self.account_id}/orders", json=payload, timeout=10)
        r.raise_for_status()
        return r.json()

    def move_sl(self, trade_id: str, instrument: str, new_sl: float):
        prec = 2 if instrument == "XAU_USD" else 1
        payload = {"stopLoss": {"price": f"{new_sl:.{prec}f}", "timeInForce": "GTC"}}
        r = self.s.put(f"{BASE_URL}/accounts/{self.account_id}/trades/{trade_id}/orders", json=payload, timeout=10)
        r.raise_for_status()

    def close_trade(self, trade_id: str):
        r = self.s.put(f"{BASE_URL}/accounts/{self.account_id}/trades/{trade_id}/close", timeout=10)
        r.raise_for_status()


def eval_signals(raw_xau: pd.DataFrame, raw_nas: pd.DataFrame):
    sigs = []

    # 1. XAU_8H_Regime
    d = build_tf_features(raw_xau, "8h")
    r, prev = d.iloc[-1], d.iloc[-2]
    b = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 25) and (r["Close"] > r["Open"])) or \
        ((r["adx14"] < 25) and (prev["z20"] < -1.8) and (r["Close"] > r["Open"]))
    s = (r["adx14"] < 25) and (prev["z20"] > 1.8) and (r["Close"] < r["Open"])
    if b or s:
        sigs.append(("XAU_8H_Regime", "XAU_USD", 1 if b else -1, 1.6 * r["atr14"], 0.006, 18, str(d.index[-1])))

    # 2. XAU_3H_Regime
    d = build_tf_features(raw_xau, "3h")
    r, prev = d.iloc[-1], d.iloc[-2]
    b = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 25) and (r["Close"] > r["Open"])) or \
        ((r["adx14"] < 25) and (prev["z20"] < -1.5) and (r["Close"] > r["Open"]))
    s = (r["adx14"] < 25) and (prev["z20"] > 1.5) and (r["Close"] < r["Open"])
    if b or s:
        sigs.append(("XAU_3H_Regime", "XAU_USD", 1 if b else -1, 1.6 * r["atr14"], 0.004, 24, str(d.index[-1])))

    # 3. XAU_6H_Donchian
    d = build_tf_features(raw_xau, "6h")
    rh = d["High"].shift(1).rolling(10).max().iloc[-1]
    rl = d["Low"].shift(1).rolling(10).min().iloc[-1]
    r = d.iloc[-1]
    b = (r["atr14"] > r["atr50"]) and (r["Close"] > rh) and (r["Close"] > r["Open"]) and (r["Close"] > r["ema50"]) and (r["Close"] > r["ema200"])
    s = (r["atr14"] > r["atr50"]) and (r["Close"] < rl) and (r["Close"] < r["Open"]) and (r["Close"] < r["ema50"]) and (r["Close"] < r["ema200"])
    if b or s:
        sigs.append(("XAU_6H_Donchian", "XAU_USD", 1 if b else -1, 2.5 * r["atr14"], 0.005, 18, str(d.index[-1])))

    # 4. NAS_3H_Regime
    d = build_tf_features(raw_nas, "3h")
    r, prev = d.iloc[-1], d.iloc[-2]
    b = ((r["Close"] > r["ema200"]) and (prev["rsi2"] < 15) and (r["Close"] > r["Open"])) or \
        ((r["adx14"] < 25) and (prev["z20"] < -1.8) and (r["Close"] > r["Open"]))
    s = (r["adx14"] < 25) and (prev["z20"] > 1.8) and (r["Close"] < r["Open"])
    if b or s:
        sigs.append(("NAS_3H_Regime", "NAS100_USD", 1 if b else -1, 2.0 * r["atr14"], 0.005, 24, str(d.index[-1])))

    # 5. NAS_8H_Donchian
    d = build_tf_features(raw_nas, "8h")
    rh = d["High"].shift(1).rolling(10).max().iloc[-1]
    rl = d["Low"].shift(1).rolling(10).min().iloc[-1]
    r = d.iloc[-1]
    b = (r["atr14"] > r["atr50"]) and (r["Close"] > rh) and (r["Close"] > r["Open"]) and (r["Close"] > r["ema50"]) and (r["Close"] > r["ema200"])
    s = (r["atr14"] > r["atr50"]) and (r["Close"] < rl) and (r["Close"] < r["Open"]) and (r["Close"] < r["ema50"]) and (r["Close"] < r["ema200"])
    if b or s:
        sigs.append(("NAS_8H_Donchian", "NAS100_USD", 1 if b else -1, 2.5 * r["atr14"], 0.005, 18, str(d.index[-1])))

    return sigs


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"last_bar": {}, "trades": {}}


def save_state(st):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=2)


def run_cycle(client: OandaClient, scale: float, dry_run: bool):
    bal = client.get_balance()
    open_trades = client.get_open_trades()
    prices = client.get_prices("XAU_USD,NAS100_USD")
    raw_xau = client.get_candles("XAU_USD", "H1", 4000)
    raw_nas = client.get_candles("NAS100_USD", "H1", 4000)
    state = load_state()

    open_ids = {tr["id"] for tr in open_trades}
    state["trades"] = {tid: meta for tid, meta in state.get("trades", {}).items() if tid in open_ids}

    print(f"[{pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}] Balance: ${bal:,.2f} | Open Trades: {len(open_trades)}")
    print(f"  Live Mid -> XAU_USD: ${prices['XAU_USD']['mid']:.2f} | NAS100_USD: {prices['NAS100_USD']['mid']:.1f}")
    print(f"  Latest Closed H1 -> XAU_USD: {raw_xau.index[-1]} | NAS100_USD: {raw_nas.index[-1]}")

    # 1. Manage BE @ +1R & MaxHold on existing open trades
    open_by_tag = {}
    for tr in open_trades:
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
            print(f"  -> Moving {tag} ({tr['id']}) SL to Breakeven (+0.05R = {new_sl:.2f})")
            if not dry_run:
                client.move_sl(tr["id"], inst, new_sl)
                meta["be_moved"] = True
        elif age_hrs >= meta["max_hours"]:
            print(f"  -> MaxHold reached for {tag} ({tr['id']}), closing trade.")
            if not dry_run:
                client.close_trade(tr["id"])

    # 2. Check new signals
    sigs = eval_signals(raw_xau, raw_nas)
    if not sigs:
        print("  No new engine signals on latest closed bars.")
    for tag, inst, side, sl_d, base_rp, max_bars, bar_ts in sigs:
        if tag in open_by_tag or state["last_bar"].get(tag) == bar_ts:
            continue
        px = prices[inst]["ask"] if side == 1 else prices[inst]["bid"]
        risk_usd = bal * base_rp * scale
        units = max(1, int(round(risk_usd / sl_d))) * side
        sl_px = px - sl_d if side == 1 else px + sl_d
        tp_px = px + 2.5 * sl_d if side == 1 else px - 2.5 * sl_d
        tf_hrs = 8 if "8H" in tag else (6 if "6H" in tag else 3)

        print(f"  SIGNAL [{tag}] {inst} {'BUY' if side==1 else 'SELL'} {abs(units)} units @ ~{px:.2f} | SL={sl_px:.2f} | TP={tp_px:.2f} | Risk=${risk_usd:.2f}")
        if not dry_run:
            res = client.place_order(inst, units, sl_px, tp_px, tag)
            tid = res.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
            if tid:
                state["trades"][tid] = {"sl_dist": sl_d, "max_hours": max_bars * tf_hrs, "be_moved": False}
            state["last_bar"][tag] = bar_ts

    if not dry_run:
        save_state(state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=float, default=2.5, help="Risk scale (1.0=Base, 2.5=Funded, 3.5=Challenge)")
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

    print(f"Starting 24/5 OANDA Demo Auto-Trader (Scale={args.scale}x, DryRun={args.dry_run})...")
    while True:
        try:
            run_cycle(client, args.scale, args.dry_run)
        except Exception as e:
            print(f"Cycle error: {e}")
        time.sleep(300)  # Check every 5 minutes


if __name__ == "__main__":
    main()
