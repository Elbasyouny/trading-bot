# Trading bot: phase 1 (backtester)

This phase answers one question before any AI or real money is involved:
**does the strategy beat simply buying the S&P 500 and holding it, after fees?**

## Setup (Windows)

1. Install Python 3.11 or newer from python.org (tick "Add Python to PATH").
2. Open a terminal in this folder and run:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Check that everything works with fake prices (no internet needed):
   ```
   python run_backtest.py --demo
   ```
4. Run it on real prices (it downloads them the first time):
   ```
   python run_backtest.py
   ```

Results go to `results/`: `report.txt` (scorecard), `equity.png` (chart),
`trades.csv` (every trade) and `equity.csv` (daily account value).

## Files

| File | What it does |
|---|---|
| `config.yaml` | Everything you can change: symbols, cash, fees, strategy settings, risk limits |
| `data.py` | Downloads daily prices: stocks from Yahoo Finance, crypto from Binance (no keys needed) |
| `strategy.py` | Decides what to hold. Has the hook where the Llama model plugs in later |
| `risk.py` | Hard limits the strategy and the AI can never override, plus the kill switch |
| `backtest.py` | Replays history day by day: decides at the close, fills at the next open |
| `run_backtest.py` | Runs it all and writes the report and chart |

## How to read the report

- **In-sample vs out-of-sample.** Change settings while looking only at the
  in-sample numbers (before 2022). Look at out-of-sample once, at the end.
  If you tune until out-of-sample looks good, you've just overfit to it and
  the backtest stops telling you anything.
- **Sharpe ratio** is return per unit of risk. Above about 1.0 is good;
  buy-and-hold S&P 500 is usually around 0.5–0.8.
- **Max drawdown** is the worst fall from a peak. Ask yourself whether you'd
  really sit through that with your own money.
- **Fees** matter a lot on a small account: at $1 per stock order, 50 orders
  a year is 5% of a $1,000 account.

## Risk guard (in `config.yaml` under `risk:`)

- No single symbol over 25% of the account; all crypto together at most 20%.
- Always at least 5% cash, no borrowing.
- Account down 3%+ in one day → no new buys the next session.
- Account 20% below its peak → **kill switch**: sell everything and stop until you restart it.
- At most 10 orders a day, and no single order over $10,000 (catches bugs that would buy far too much).

## Roadmap

1. **Backtester** ← you are here
2. **Llama news model.** Run Llama locally with Ollama, have it score news
   headlines from -1 (bearish) to +1 (bullish), then fine-tune it with QLoRA
   (Quantized Low-Rank Adaptation) on headlines labeled with what the price
   did afterward. A desktop RTX 4070 has 12 GB of VRAM (video memory), enough
   for an 8-billion-parameter model. The laptop 4070 has only 8 GB, which can
   run the model but makes fine-tuning tight. Its scores feed `llm_weight` in
   the config, and the backtest shows whether it actually helps.
3. **Paper trading.** Same code, connected to an Interactive Brokers paper
   account and the Binance testnet, so it trades fake money with live prices
   for a few weeks.
4. **Live, small.** Real orders with a small amount, risk guard on.

**API key safety (for phases 3–4):** create Binance keys with **withdrawals
disabled** and restricted to your IP address, and keep keys in a `.env` file,
never in the code.
