# Trading bot

A trend-following bot for US stocks/ETFs (exchange-traded funds) and a little crypto,
traded through Binance. It runs on your own Windows PC. A local Llama model (through
Ollama) will later read news headlines and can veto or resize buys, but never force one.

**Where things stand:** Step 1 (backtester + unit tests) and Step 2 (paper trading) are
done. The Llama news analyst, fine-tuning and live trading are Steps 3 to 5 (see the roadmap).

## One-click launchers (double-click in Explorer)

| File | What it does |
|---|---|
| `setup.bat` | One-time setup: creates `.venv`, installs the packages, runs the tests |
| `run_backtest.bat` | Backtest on real prices, writes `results/` |
| `paper_trade.bat` | Paper trading run now (catches up every finished day since the last run) |
| `status.bat` | Both paper accounts at a glance. Downloads nothing, changes nothing |
| `schedule_daily.bat` | Windows Task Scheduler task: paper trading every day at 08:00 Kuwait time, and as soon as possible after a missed start |
| `unschedule.bat` | Removes that task (the paper accounts are kept) |
| `check_llama.bat` | Checks Ollama runs, downloads the model from `config.yaml`, scores two test headlines |

## Setup (Windows)

1. Python 3.11 or newer must be installed (`py --list` shows what you have).
2. Double-click `setup.bat`, or open a terminal in this folder and run:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Check that everything works with fake prices (no internet needed):
   ```
   python run_backtest.py --demo
   ```
4. Run it on real prices (downloads them the first time into `data/`):
   ```
   python run_backtest.py              # add --refresh to re-download
   ```
5. Run the unit tests (about 25 seconds):
   ```
   python -m pytest
   ```

Results go to `results/`: `report.txt` (scorecard), `equity.png` (chart),
`trades.csv` and `trades_fresh_start_oos.csv` (every trade) and `equity.csv`
(daily account value).

## Files

| File | What it does |
|---|---|
| `config.yaml` | Everything you can change: symbols, cash, costs, strategy settings, risk limits, Llama and paper settings |
| `data.py` | Downloads daily prices: stocks from Yahoo Finance (yfinance), crypto from Binance's public klines (no keys needed) |
| `strategy.py` | Decides what to hold (trend + momentum, sized by inverse volatility). Llama scores plug in here |
| `risk.py` | The risk guard: hard limits the strategy and the AI can never override, plus the kill switch |
| `engine.py` | Processes one trading day: fill yesterday's orders at today's open, value at the close, decide tomorrow's orders. Shared by the backtest and the paper trader |
| `backtest.py` | Replays history day by day through `engine.py` |
| `run_backtest.py` | Runs the backtests and writes the report and chart |
| `paper_trade.py` | Paper trading: two fake accounts on real prices, through the same `engine.py` |
| `scheduler.py` | Creates/removes the daily Task Scheduler task (used by the .bat files) |
| `news.py` | Keeps a headline archive (Google News RSS + Yahoo). Step 3 |
| `llm.py` | Scores headlines with Llama through Ollama. Step 3 |
| `tests/` | pytest unit tests: engine, risk guard, data, paper trading |

## Paper trading (fake money, real prices)

Two fake accounts, each starting with `paper.start_cash` from `config.yaml`:

- **baseline:** the strategy plus the risk guard.
- **llama:** the same, plus Llama news scores weighted by `llm.weight`. Until Step 3
  collects news, it has no scores and trades exactly like baseline.

Each run (`paper_trade.bat`, or the daily scheduled task):

1. Downloads fresh prices (retrying if Yahoo hiccups).
2. Finds every trading day since the last run that is **completely over**: the US session
   closed (4:15 pm New York, with summer/winter time handled by `zoneinfo`) and that day's
   crypto candle closed (midnight UTC). Today's session is never processed before it ends.
   08:00 Kuwait is after both, so the scheduled run always has yesterday's full day.
3. Feeds those days, oldest first, through `engine.step_day`, exactly like the backtest:
   orders fill at the next open, the account is valued at the close, and orders are
   decided weekly. Days missed while the PC was off are caught up the same way, as if
   the bot had been running. The very first run only decides orders on the latest day.
4. Writes `paper/<account>/state.json`, `trades.csv`, `equity.csv` and
   `paper/paper_trade.log`, and prints a summary against buy & hold SPY since the start.

Details the backtest doesn't need:

- **Real prices.** Orders fill at real traded prices; the strategy's signals use the same
  dividend-adjusted prices as the backtest.
- **Dividends** are paid into the account as cash minus 30% US withholding tax
  (`paper.dividend_withholding_pct`), and so is buy & hold, for a fair comparison.
- **Stock splits.** After a split, Yahoo shows all past prices in the new share units. The
  run notices that yesterday's saved price changed, checks that a recent split explains it,
  and converts share counts so the account's value doesn't jump.
- **Bad data stops the run.** A one-day move over 50% for a stock (70% for crypto), or a
  price change no split explains, stops the run before that day instead of trading on it.
  A day with a missing price waits for the next run.
- **Kill switch.** If it fires, the account sells everything and stays in cash. To restart
  it yourself: `.venv\Scripts\python paper_trade.py --rearm baseline` (the 20% limit then
  counts from the current value).
- **Safe files.** Files are written to a temporary file and then renamed, so a power cut can't
  leave half a file. A lock file stops a manual run and the scheduled run from clashing.

## How to read the report

- **In-sample vs out-of-sample.** Change settings while looking only at the
  in-sample numbers (before 2022). Look at out-of-sample once, at the end.
  If you tune until out-of-sample looks good, you've just overfit to it and
  the backtest stops telling you anything.
- **Two out-of-sample sections.** "Same bot" continues the bot that started in 2015.
  If its kill switch fired before 2022, it has been sitting in cash and that section
  shows 0%. "Fresh start" is a brand-new bot with the same rules, started on the
  first out-of-sample day. That one is the honest test of the strategy on new data.
- **Sharpe ratio** is return per unit of risk. Above about 1.0 is good;
  buy-and-hold S&P 500 is usually around 0.5–0.8.
- **Max drawdown** is the worst fall from a peak. Ask yourself whether you'd
  really sit through that with your own money.
- **Costs.** Binance Stocks charges no commission, but the backtest assumes you buy
  0.10% above and sell 0.10% below the quoted open (slippage). Crypto pays the 0.10%
  Binance spot fee plus 0.05% slippage. Cash earns no interest in the backtest.
- **Hindsight in the symbol list.** NVDA, AAPL, MSFT, GOOGL and AMZN were picked
  knowing they were the big winners of the last ten years. Any backtest on them
  looks better than the bot would have done if you had picked symbols in 2015.

## Risk guard (in `config.yaml` under `risk:`)

- No single symbol over 25% of the account; all crypto together at most 20%.
- Always at least 5% cash, no borrowing (no leverage, no short selling).
- Account down 3%+ in one day → no buy orders for the next session. (The bot only
  places orders on rebalance days, so this only matters when the loss day is one.)
- Account 20% below its peak → **kill switch**: sell everything (even tiny leftovers)
  and stop until you restart it.
- At most 10 orders a day, no single order over $10,000 ("fat-finger" cap), and no
  order under $5 (the Binance minimum).

How the limits are enforced on each rebalance:

1. The strategy's target weights are trimmed to the limits (`clamp_weights`).
2. The engine turns targets into orders. Small changes (under 3% of the account) are
   skipped to save costs, unless a limit is broken. Then it sells at least $5 (one
   minimum order), even if the overshoot is smaller.
3. The guard checks the account the orders will leave behind, valued at the prices the
   decision used, and fixes it: it sells more where needed (largest holding first),
   then shrinks buys (`fit_to_limits`). Then the per-order rules apply (`filter_orders`).
4. At the next open the orders fill. A buy that costs more than the cash available is
   shrunk, so cash never goes below zero.

Two things the limits can't do, by design: an overnight price jump between the
decision (close) and the fill (next open) can move a position a little past a limit,
which the next rebalance fixes; and a holding worth less than the $5 minimum order
can't be sold except by the kill switch.

## Tests

`python -m pytest` runs 62 tests. The engine and risk guard tests check:

- **No lookahead:** the strategy only ever sees prices up to the decision day;
  replacing all prices after a day with random numbers changes nothing up to that
  day; every fill happens at the next day's open.
- **Cash never goes negative**, even with violent overnight jumps and high costs.
- **Limits hold after every rebalance**, with the real strategy and with a random
  strategy that asks for far too much, plus hand-made cases (prices drifting up until
  cash is under 5%, crypto creeping over 20%, a position $3 over its cap).
- **Kill switch:** sells everything the next day (including a $3 leftover), never
  buys again, and stays on after the state is saved and reloaded.

The paper trading tests check: when a day counts as finished (winter and summer time);
catching up 40 days in one run gives exactly the same accounts as 40 daily runs, and the
same values as calling the engine directly; running twice changes nothing; a missing price
waits; an impossible price jump or an unexplained price change stops the run; a 10-for-1
split keeps the account's value; dividends are paid after tax; the run lock; the task's
08:00 Kuwait start time.

## Roadmap

1. **Backtester + tests** ← done
2. **Paper trading:** `paper_trade.py` runs two fake accounts ("baseline" and
   "llama") on real prices, once a day from Windows Task Scheduler ← done
3. **Llama news analyst:** Ollama + llama3.1:8b scores headlines from -1 (bearish)
   to +1 (bullish) for the "llama" account.
4. **Fine-tuning:** QLoRA (Quantized Low-Rank Adaptation) on headlines labeled by what
   the price did over the next 5 trading days, on the RTX 4070 (12 GB VRAM, video
   memory). Used only if it beats the untuned model on held-out data.
5. **Live, small:** `live_trade.py` sends real orders through the Binance Stocks API
   and Binance spot, with a small capital cap. Off by default; only you turn it on.

**API key safety (Step 5):** create Binance keys with **withdrawals disabled** and
**IP restriction on**, and keep them in a `.env` file (never in the code, never in git).
