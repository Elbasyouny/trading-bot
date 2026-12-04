# Trading bot: an ML stock picker for a $50 Binance account, tested honestly

> **Disclaimer.** This is an educational and research project. It is **not financial advice** and
> comes with no guarantee of any result. Trading can lose money. The live mode trades real money at
> its user's own risk, and the author offers no advice, signals or money management to anyone.

A Python bot that trades US stocks on Binance Stocks (plus a little crypto) from a Windows PC,
with a hard $50 cap. Its live strategy is a machine-learning stock picker trained only on market
data. The money waits in the S&P 500 (SPY), and the bot buys one stock only when it expects that
stock to beat SPY by more than the fees.

The interesting part isn't profit: the bot mostly doesn't beat SPY. It's the process. Every idea
was tested with methods that make cheating on the past hard, and the results are reported as they
came out, including the ones that failed.

## Highlights

- **One engine for everything.** Backtests, paper trading and live trading decide orders through
  the same code, so what was tested is what trades.
- **A risk guard the strategy and the AI can't override:** position limits, at least 5% cash, no
  leverage, a buy freeze after a 3% daily loss, a 20% kill switch (sell everything and stop),
  and caps on order count and size.
- **Live-trading safety in code:** an endpoint allow-list (margin, futures, loans, withdrawals and
  transfers are unreachable); a check of the API key's permissions before every live run (it refuses
  keys that allow withdrawals or lack IP restriction); a capital cap; a typed confirmation or
  explicit arming before real orders; every request and response logged with the secrets removed.
- **Machine learning done carefully:** training year by year on the past only ("walk-forward"),
  with labels that end before the test period; tests proving no feature sees the future;
  calibration against the "winner's curse" (the best of 500 noisy forecasts always looks too good);
  a selection rule written down before running; and **one** final test on years never used before.
- **185 unit tests**, no network needed.

## Results

The one-time test on unseen years, 2022-01-03 to 2026-12-02: $50 start, Binance's real stock fee
($0.17 minimum per order), the AI retrained each year on earlier years only.

| Bot | End value (no kill switch) | Worst drop | With the 20% kill switch |
|---|---|---|---|
| SPY bought once | $75.74 | -22.8% | $40.09, stopped June 2022 |
| AI + SPY (hold 10 days, 1 pick) | **$91.78** | -20.9% | $39.98, stopped June 2022 |
| Dip-buying rule (5 stocks of $9) | $26.96 | -46.1% | $39.58, stopped January 2022 |

What it means:

- **The AI's lead came from only 2 trades, both in 2022** (IDXX +12%, TER +34%). After that it
  mostly held SPY, because its forecasts rarely cleared the fees. Two wins are far too few to call
  it skill.
- **At $50, fees decide almost everything.** The $0.17 minimum is 1.9% of a $9 position per order.
  The textbook dip-buying rule lost $23 of its $50 in early 2022, $19.72 of that in fees.
- **A 20% kill switch would have stopped every version in 2022**, even plain SPY.
- **Survivorship bias:** the stock list is today's, which flatters any stock picker.

Every research run, setting and result is in [docs/DETAILS.md](docs/DETAILS.md).

## How it works

```mermaid
flowchart LR
  A["Daily prices<br/>~500 stocks + SPY"] --> B["27 features<br/>per stock-day"]
  B --> C["Gradient-boosted trees<br/>retrained once a year"]
  C --> D["Calibrated forecast:<br/>gain over SPY in 10 days"]
  D --> E["SPY, or one pick if the<br/>forecast beats fees + 1%"]
  E --> F["Risk guard:<br/>hard limits, kill switch"]
  F --> G["Market orders on<br/>Binance Stocks"]
```

Also in the repo: the dip-buying rule (Connors' 2-day RSI), a weekly trend + momentum strategy,
paper trading on real prices, and a local Llama 3.1 model (through Ollama) that scores news
headlines and can veto buys in a paper account.

## Project layout

| Path | What it is |
|---|---|
| `engine.py`, `backtest.py` | Processes one trading day (fills, valuation, orders); replays history |
| `strategy.py` | The trend + momentum and dip-buying strategies |
| `picker.py`, `picker_live.py` | The ML stock picker (features, model, calibration) and its live version |
| `risk.py` | The risk guard |
| `live_trade.py`, `binance_api.py` | Live trading and a small, allow-listed Binance client |
| `paper_trade.py` | Paper trading with fake money on real prices |
| `data.py`, `universe.py` | Price downloads (Yahoo Finance, Binance) and the ~500-stock universe |
| `news.py`, `llm.py` | News headlines and Llama scoring |
| `research_*.py` | Research scripts (nothing in them trades) |
| `tests/` | 185 unit tests |
| `docs/` | Full notes ([DETAILS.md](docs/DETAILS.md)) and the original spec |

## Try it

Windows with Python 3.11 or newer:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                  # 185 tests, no internet needed
python run_backtest.py --demo     # a backtest on made-up prices
python run_backtest.py            # real prices, downloaded from Yahoo Finance into data/
```

Live trading needs your own Binance API keys in a `.env` file (see `.env.example`) and does
nothing until you turn it on. Read [docs/DETAILS.md](docs/DETAILS.md) first. Market data comes
from Yahoo Finance through yfinance, for personal use, and is not included in this repository.

## How it was built

By Mohamed, a computer engineering student, with Claude Code (Anthropic's AI coding assistant) as
a pair programmer. The original instructions are in
[docs/CLAUDE_CODE_PROMPT.md](docs/CLAUDE_CODE_PROMPT.md), and the commits written with it say so.

## License

MIT: see [LICENSE](LICENSE). Provided "as is", without warranty of any kind.
