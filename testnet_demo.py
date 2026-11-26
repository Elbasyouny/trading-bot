"""Crypto trading demo on the Binance spot TESTNET (fake money), e.g. for one hour.

  python testnet_demo.py --minutes 60

It runs the bot's own strategy, engine and risk guard on 1-MINUTE candles instead of daily ones
(the same code, sped up 1440x), trading BTCUSDT and ETHUSDT on the testnet through the same order
code as live_trade.py. Every minute: read the last hour of 1-minute candles, let the engine decide,
send the orders, update the ledger. At the end it sells everything and writes a report.

Settings: 5- and 20-minute moving averages, 15-minute momentum, 20-minute volatility (the daily
bot uses 50/200/126/60 days). All risk limits apply as configured, including the 20% crypto cap.

Read the results with care:
  - fake money, and prices come from the testnet's own thin order book: they can jump, and they
    differ from real Binance;
  - the testnet charges no fees, so the report adds what real 0.1% fees would have cost;
  - one hour says nothing about whether the strategy makes money. It tests the machinery:
    repeated orders, fills, the ledger and the limits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from binance_api import SPOT_TESTNET, BinanceClient, load_env
from engine import Account, decide_orders
from live_trade import BinanceBroker, execute_orders, new_state, setup_logging
from risk import Order, RiskGuard, RiskLimits
from strategy import TrendMomentumStrategy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "live" / "testnet"
FAST, SLOW, MOMENTUM, VOL = 5, 20, 15, 20      # minutes
REAL_FEE = 0.001                                # Binance spot fee per trade, 0.1%


def minute_closes(client: BinanceClient, symbols: list[str], limit: int = 60) -> pd.DataFrame:
    """Closes of the last `limit` FINISHED 1-minute candles, one column per symbol."""
    now_ms = time.time() * 1000
    cols = {}
    for sym in symbols:
        rows = [r for r in client.spot_klines(sym, "1m", limit + 1) if r[6] < now_ms]   # drop the open candle
        cols[sym] = pd.Series([float(r[4]) for r in rows], index=pd.to_datetime([r[0] for r in rows], unit="ms"))
    return pd.DataFrame(cols).dropna()


def wait_for_next_minute() -> None:
    """Sleep until 3 seconds after the next minute starts (that minute's candle has closed)."""
    time.sleep(60 - (time.time() % 60) + 3)


def run_demo(broker, get_closes, minutes: int, budget: float, limits: RiskLimits, crypto: list[str],
             wait=wait_for_next_minute, log=print) -> dict:
    strategy = TrendMomentumStrategy(FAST, SLOW, MOMENTUM, VOL, 0.0)
    guard = RiskGuard(limits, crypto)
    state = new_state(budget, "demo")
    rows, fills, first_prices, last_prices = [], [], None, None

    def value(prices) -> tuple[float, float]:
        held = sum(q * prices[s] for s, q in state["positions"].items() if q > 0)
        return state["cash"] + held, held

    try:
        for i in range(1, minutes + 1):
            wait()
            try:
                closes = get_closes()
                snap = broker.snapshot()
                prices = pd.Series({s: snap.prices[s] for s in crypto}, dtype=float)
                first_prices = prices if first_prices is None else first_prices
                last_prices = prices
                equity, held = value(prices)
                t = closes.index[-1]
                n_events = len(guard.events)
                guard.update_equity(t, equity)
                positions = {s: q for s, q in state["positions"].items() if q > 0}
                if guard.killed:
                    orders = guard.filter_orders(t, [Order(s, -q, prices[s]) for s, q in positions.items()])
                else:
                    orders = decide_orders(Account(cash=state["cash"], positions=dict(positions)), guard, strategy,
                                           set(crypto), t, closes, prices, equity, 0.03, None)
                new = execute_orders(orders, broker, snap, state, budget, limits, set(crypto), lambda s: None)
                fills += [{"minute": i, "time_utc": datetime.now(timezone.utc).strftime("%H:%M:%S"), **f.__dict__} for f in new]
                equity, held = value(prices)
                rows.append({"minute": i, "time_utc": datetime.now(timezone.utc).strftime("%H:%M"), "equity": equity,
                             "in_crypto": held, **{f"{s}_price": prices[s] for s in crypto}})
                trades = "; ".join(f"{f.side} {f.symbol} ${f.value:,.2f}" for f in new) or "no trade"
                log(f"[{i:3d}/{minutes}] equity ${equity:,.2f} (in crypto ${held:,.2f})  {trades}")
                for _, m in guard.events[n_events:]:
                    log(f"           RISK GUARD: {m}")
            except Exception as e:                  # one bad minute (network hiccup) must not end the demo
                log(f"[{i:3d}/{minutes}] skipped this minute: {type(e).__name__}: {e}")
    finally:
        try:                                        # close everything so the result is a clean number
            snap = broker.snapshot()
            last_prices = pd.Series({s: snap.prices[s] for s in crypto}, dtype=float)
            sells = [Order(s, -q, last_prices[s]) for s, q in state["positions"].items() if q > 0]
            for f in execute_orders(sells, broker, snap, state, budget, limits, set(crypto), lambda s: None):
                fills.append({"minute": "end", "time_utc": datetime.now(timezone.utc).strftime("%H:%M:%S"), **f.__dict__})
        except Exception as e:
            log(f"Couldn't sell everything at the end: {e}")
    end_equity = value(last_prices)[0] if last_prices is not None else budget
    return {"rows": rows, "fills": fills, "end_equity": end_equity, "budget": budget,
            "first_prices": first_prices, "last_prices": last_prices, "events": guard.events}


def report(res: dict, crypto: list[str]) -> str:
    budget, end = res["budget"], res["end_equity"]
    fills = pd.DataFrame(res["fills"])
    volume = float(fills["value"].sum()) if len(fills) else 0.0
    eq = pd.Series([budget] + [r["equity"] for r in res["rows"]] + [end])
    max_dd = float((eq / eq.cummax() - 1).min())
    pnl = end - budget
    lines = [
        f"TESTNET crypto demo (FAKE money), {len(res['rows'])} minutes",
        f"Bot budget ${budget:,.2f}  ->  ${end:,.2f}   P&L {pnl:+,.2f} USDT ({pnl / budget:+.3%})",
        f"Trades: {len(fills)} ({int((fills['side'] == 'BUY').sum()) if len(fills) else 0} buys, "
        f"{int((fills['side'] == 'SELL').sum()) if len(fills) else 0} sells), volume ${volume:,.2f}",
        f"Real Binance fees (0.1%) would have been about ${volume * REAL_FEE:,.2f} "
        f"-> P&L after fees {pnl - volume * REAL_FEE:+,.2f}",
        f"Most in crypto at once: ${max((r['in_crypto'] for r in res['rows']), default=0):,.2f} "
        f"(risk limit: 20% of the account)",
        f"Worst drop from a peak: {max_dd:.3%}",
    ]
    if res["first_prices"] is not None:
        moves = ", ".join(f"{s} {res['last_prices'][s] / res['first_prices'][s] - 1:+.3%}" for s in crypto)
        lines.append(f"Same hour on the testnet: {moves}")
    if res["events"]:
        lines.append("Risk guard: " + "; ".join(m for _, m in res["events"][-5:]))
    if len(fills):
        lines.append("\nTrades:")
        for f in res["fills"]:
            lines.append(f"  {f['time_utc']}  {f['side']:4s} {f['symbol']:8s} {f['qty']:.6f} @ {f['price']:,.2f} "
                         f"= ${f['value']:,.2f}  ({f['status']})")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Crypto trading demo on the Binance spot TESTNET (fake money).")
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--budget", type=float, default=1000.0, help="fake USDT the bot may use")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    env = load_env(ROOT / ".env")
    OUT.mkdir(parents=True, exist_ok=True)
    setup_logging(OUT)                      # order warnings (skipped or refused orders) show up live too
    client = BinanceClient(env.get("BINANCE_TESTNET_API_KEY"), env.get("BINANCE_TESTNET_API_SECRET"),
                           SPOT_TESTNET, log_file=OUT / "demo_api.jsonl")
    if not client.has_keys:
        print("No BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET in .env.")
        return 2
    client.sync_time()
    crypto = list(cfg["crypto"])
    broker = BinanceBroker(client, cfg, testnet=True)
    print(f"TESTNET demo (fake money): {args.minutes} minutes, budget ${args.budget:,.0f}, "
          f"trading {', '.join(crypto)} on 1-minute candles. Started {datetime.now():%H:%M} (PC time).", flush=True)
    res = run_demo(broker, lambda: minute_closes(client, crypto), args.minutes, args.budget,
                   RiskLimits(**cfg["risk"]), crypto, log=lambda m: print(m, flush=True))
    text = report(res, crypto)
    print("\n" + text, flush=True)
    (OUT / "demo_report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame(res["rows"]).to_csv(OUT / "demo_equity.csv", index=False)
    pd.DataFrame(res["fills"]).to_csv(OUT / "demo_trades.csv", index=False)
    (OUT / "demo_result.json").write_text(json.dumps({"end_equity": res["end_equity"], "budget": res["budget"]}))
    print(f"\nFiles: {OUT}\\demo_report.txt, demo_trades.csv, demo_equity.csv, demo_api.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
