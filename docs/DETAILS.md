# Trading bot: detailed notes

The project's full lab notebook, written while building it and addressed to the bot's owner
("you"): every launcher, setting, research run and result. The short overview is the
[README](../README.md). Not financial advice; see the disclaimer there.

The bot started as a trend-following bot for US stocks/ETFs (exchange-traded funds) and a little crypto,
traded through Binance. It runs on your own Windows PC. A local Llama model (through
Ollama) will later read news headlines and can veto or resize buys, but never force one.

**Where things stand:** Steps 1, 2, 3 and 5 are done: backtester + unit tests, paper trading,
the Llama news analyst, and live trading (built and tested, OFF until you turn it on). Step 4,
fine-tuning, is still to do (see the roadmap).

## One-click launchers (double-click in Explorer)

| File | What it does |
|---|---|
| `setup.bat` | One-time setup: creates `.venv`, installs the packages, runs the tests |
| `run_backtest.bat` | Backtest on real prices, writes `results/` |
| `paper_trade.bat` | Paper trading run now (catches up every finished day since the last run) |
| `status.bat` | Both paper accounts at a glance. Downloads nothing, changes nothing |
| `schedule_daily.bat` | Windows Task Scheduler task: paper trading every day at 08:00 Kuwait time, and as soon as possible after a missed start |
| `unschedule.bat` | Removes that task (the paper accounts are kept) |
| `check_llama.bat` | Checks Ollama runs, downloads the model from `config.yaml`, scores test headlines |
| `live_dry_run.bat` | Live trading, dry run: what the bot would buy/sell with your real account now. Sends nothing |
| `live_check.bat` | Read-only test of your Binance API key: its permissions and your balances |
| `live_testnet.bat` | Buys and sells a little BTC/ETH on the Binance spot testnet (fake money) |
| `live_trade.bat` | **REAL orders.** Shows the plan, then you type a confirmation |
| `schedule_live.bat` / `unschedule_live.bat` | **REAL money** every weekday, hourly 17:45-23:45 Kuwait (asks you to type the arm phrase first) / stop it |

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
| `strategy.py` | Decides what to hold: the weekly trend + momentum strategy (sized by inverse volatility), and the daily dip-buying strategy (`DipBuyStrategy`). Llama scores plug in here |
| `universe.py` | The wider universe: Binance's list of ~6,300 fractional stocks, ranked by dollar volume, leveraged/inverse funds removed, prices in `data/universe/`. Keeps the pool's prices up to date for the daily paper account and live trading |
| `research_daily.py` | Research only: backtests the daily bot against the weekly one and buy & hold, on your 9 symbols and (`--wide`) the wider universe. Writes `results/daily/` |
| `research_hourly.py` | Research only: the daily bot vs the same rule checked every hour vs an hourly rule, on 2 years of hourly prices (`--download` first). Writes `results/hourly/` |
| `research_fees.py` | Research only: the daily rule with Binance's real $0.17-minimum stock fee at $50, holding 5, 3, 2 or 1 stocks; 2015-2021 only. Writes `results/fees/` |
| `picker.py` | The trade-picker AI: 27 features per stock-day, a gradient-boosted tree model (scikit-learn) predicting the next 5-20 days' gain, and `PickerStrategy`, which buys only what beats the round-trip fee |
| `research_picker.py` | Research only: trains the picker year by year inside 2015-2021 (walk-forward) and replays its trades at $50 with real fees. Writes `results/picker/` |
| `research_picker_spy.py` | Research only: version 2 of the picker: learns gains over SPY per unit of risk, calm stocks only, money parked in SPY. Writes `results/picker_spy/` |
| `research_picker_choose.py` | Research only: calibrates version 2's forecasts year by year and chooses one setting by a rule fixed in advance (or "hold SPY"). Writes `results/picker_choose/` |
| `research_picker_final.py` | Research only: the one-time test of the chosen AI+SPY setting on the unseen years 2022-now, against SPY bought once and the live dip rule. Writes `results/picker_final/` |
| `picker_live.py` | The trade-picker AI for live trading (`live.strategy: ai_spy`): trains the year's model like the one-time test did, forecasts today's stocks, and runs the tested AI+SPY rule |
| `risk.py` | The risk guard: hard limits the strategy and the AI can never override, plus the kill switch |
| `engine.py` | Processes one trading day: fill yesterday's orders at today's open, value at the close, decide tomorrow's orders. Shared by the backtest and the paper trader |
| `backtest.py` | Replays history day by day through `engine.py` |
| `run_backtest.py` | Runs the backtests and writes the report and chart |
| `paper_trade.py` | Paper trading: two fake accounts on real prices, through the same `engine.py` |
| `live_trade.py` | Live trading with your Binance account (dry run by default), same engine and risk guard |
| `binance_api.py` | Small Binance client: spot + Stocks API, request signing, endpoint allow-list, full request log |
| `.env.example` | Template for `.env`, where your API keys go (never committed) |
| `scheduler.py` | Creates/removes the daily Task Scheduler task (used by the .bat files) |
| `news.py` | Keeps a growing headline archive (Google News RSS + Yahoo Finance) in `data/news/headlines.csv` |
| `llm.py` | Scores headlines with Llama through Ollama, saved in `data/news/scores.csv`; turns them into daily scores |
| `tests/` | pytest unit tests: engine, risk guard, data, paper trading, news and Llama |

## Paper trading (fake money, real prices)

Three fake accounts, each starting with `paper.start_cash` from `config.yaml`:

- **baseline:** the weekly trend strategy plus the risk guard.
- **llama:** the same, plus Llama news scores weighted by `llm.weight` (see "Llama news
  analyst" below).
- **daily:** the daily dip-buying strategy (`daily:` in `config.yaml`, see "A daily bot" below)
  on the config symbols plus the ~500-stock pool, deciding every trading day. Each run first
  brings the pool's prices up to date (a few minutes). One pool stock with a missing or odd
  price can't stop this account: only the config symbols and what the account owns are checked.
  If the pool can't be loaded, the other accounts still run and this one catches up next time.
  Switch it off with `paper.run_daily_account: false`.

Each run (`paper_trade.bat`, or the daily scheduled task):

1. Downloads fresh prices (retrying if Yahoo hiccups). For the llama account it also saves
   new headlines and scores them with Llama. If Ollama isn't running, it logs that and the
   llama account continues without Llama scores (it trades like baseline) instead of crashing.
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

## Llama news analyst (runs on your GPU through Ollama)

- **Model:** `llm.model` in `config.yaml` (now `llama3.1:8b`, 4.9 GB). `check_llama.bat`
  checks Ollama runs, downloads the model if needed and scores test headlines.
- **Headlines:** every paper run saves new headlines for each symbol to
  `data/news/headlines.csv`: Google News RSS (searches like "Apple stock" or
  "Bitcoin crypto"), plus Yahoo Finance for stocks. Each headline is kept once.
  That's about 380 new headlines a day, and the archive grows into Step 4's training data.
- **Scores:** each new headline is scored once, from -1 (very bearish) to +1 (very
  bullish) for the next 5 trading days, saved in `data/news/scores.csv`, newest first, at most
  `llm.max_new_headlines_per_run` per run. Irrelevant or unclear headlines get 0.
  On the RTX 4070 that takes about 0.4 s per headline (temperature 0, JSON output), so a
  normal day's ~380 headlines take under 3 minutes.
- **Speed note:** `llm.py` talks to Ollama at `127.0.0.1`, not `localhost`. On Windows,
  `localhost` tries IPv6 first; Ollama only listens on IPv4, so every request waited 2 seconds.
- **Daily score:** for trading day D, the average score of each symbol's headlines from the last
  `llm.news_window_days` days, counting only headlines published by 20:00 UTC on D. That is at
  or before the 4 pm New York close in summer and winter, so the bot never uses news it
  couldn't have had at the close.
- **How it's used:** score = (1 - weight) x trend signal + weight x Llama score, with
  `llm.weight` = 0.3. Llama can veto a buy (a strongly negative score drops it under the 0.5
  buy threshold) or resize it, but never buys something the trend rule rejects.

## Live trading with your Binance account (Step 5)

Nothing real happens unless **you** start it. The bot never places a real order on its own
initiative, and nobody turns live mode on for you.

**How a live run works** (during US market hours):

1. Downloads prices; the decision day is the latest finished US session, as in paper trading.
2. Reads your balances and live prices from Binance. The bot manages only its **own** money: a
   ledger that starts at `live.capital_cap` (now $50) plus the coins and shares it bought itself.
   Anything else in your account is not the bot's and is never sold.
3. The same strategy, engine and risk guard as the backtest and paper accounts decide.
   `live.strategy` picks the strategy:
   - `daily` (until 2026-12-04): decides **every trading day** with the dip-buying strategy over your 9
     symbols plus the ~500-stock pool. It first brings the pool's prices up to the decision day
     (a few minutes, once a day; a later run that day reuses them). It asks Binance for live prices
     only of the stocks it holds or is about to trade, and the plan says **why** for each order
     ("2-day RSI 0.3: a sharp dip" or "closed above its 5-day average: it bounced"). With $50 that's
     up to 5 positions of about $9, just over Binance's $5 minimum order.
   - `daily` with **`check_every_hour: true`** (until 2026-12-04): the same rule, checked **every hour** with the
     price at that moment as "today" (the best version in "Research: checking every hour" below).
     Live prices for the ~500 stocks come from Yahoo's quote service (about 2 seconds for all of
     them); only prices from today's regular session count. If Yahoo doesn't answer, only the
     config stocks (priced by Binance) can be bought that hour. `live_trade.bat` shows the plan,
     asks you to type `REAL ORDERS EVERY HOUR UP TO $50` once, then keeps running and checks every
     hour until the close (leave the window open; close it to stop). The scheduled task runs from
     17:45 Kuwait every hour until 23:45. The hard limits count over the whole day: at most 10
     orders a day; the kill switch is checked every hour; falling 3% below the day's first check
     stops new buys for the rest of the day.
   - `ai_spy` (now, since 2026-12-04): the trade-picker AI ("AI+SPY", `picker_live.py`, see below). Decides **once a
     day**, at the first run after a US close; later runs that day do nothing.
   - `baseline` (weekly trend) or `llama` (the same plus Llama news).
4. Sells first, then buys, all plain MARKET orders:
   - **Crypto:** Binance spot. Buys are for a USDT amount, sells for a coin quantity.
   - **Stocks:** the Binance Stocks API (`/sapi/v1/equity/order/place`). Buys are for a dollar
     amount (fractional shares), sells for a share quantity. `tokenize=false`, so you hold plain
     shares, not tokens. Stocks are paid in **USDC** (`live.stock_cash_asset`): Binance refused
     USDT with error 486201 on the first real order. Sells settle as USDC in the Funding wallet.
   - Stock market orders only work in regular hours (9:30-16:00 New York), so run it at
     **17:35-23:55 Kuwait in winter, 16:35-22:55 in summer**, Monday to Friday. On half days
     (the day after Thanksgiving, and Dec 24 / Jul 3 on Monday-Thursday) the market closes at
     1 pm New York (21:00 Kuwait in winter) and the bot refuses after 12:55 pm.

**Safety, checked in code before anything is sent:**

- **Endpoint allow-list.** `binance_api.py` can only call plain spot orders, Stocks API orders,
  and read-only account endpoints. Margin, futures, loans, withdrawals and transfers are
  unreachable, even by a bug.
- **API key check before every live run.** The bot reads the key's permissions from Binance and
  refuses to trade if withdrawals, futures, margin loans, transfers or options are enabled, or
  if IP restriction is off.
- **Hard limits right before every order:** the bot's holdings never go above `capital_cap` (even
  after profits). It never spends more than its own cash or the wallet's real balance, and never
  sells more than it owns or the wallet holds. All the risk guard limits apply too.
- **Each decision day is traded once.** Running it twice does nothing. State is saved after
  every fill, so a crash or a stock order still open is picked up by the next run.
- **Real orders need a typed confirmation** (`REAL ORDERS UP TO $50`). Scheduled runs only work
  after you arm them yourself with a typed confirmation, and raising the cap needs arming again.
- **Logs:** every request and response goes to `live/binance_api.jsonl` (no keys, no
  signatures); runs go to `live/live_trade.log`, and fills to `live/trades.csv`.

**Steps to go live (in this order):**

1. **Binance app:** enable Binance Stocks, sign the US stock trading disclaimer (orders are
   rejected until you do), and put the money in your **Spot wallet**: **USDC for stocks** and
   **USDT for crypto** (for $50, for example $40 of USDC and $10 of USDT).
2. **Read-only key:** binance.com > Profile > API Management > Create API (System generated).
   Tick **only "Enable Reading"**, and set "Restrict access to trusted IPs only" to your home IP.
   Copy `.env.example` to `.env` and paste the key and secret there (never anywhere else).
   Run `live_check.bat`: it shows the key's permissions and your balances.
3. **Testnet (fake money):** log in at https://testnet.binance.vision, generate an HMAC key, put
   it in `.env` as `BINANCE_TESTNET_*`, and run `live_testnet.bat`. It buys and sells a little
   BTC and ETH through the same order code.
4. **Trading key:** edit the key (or make a new one) to also tick **"Enable Spot & Margin
   Trading"**. **Withdrawals stay DISABLED, IP restriction stays ON**, and nothing else is ticked.
   (The permission is named "Spot & Margin", but the bot can't reach margin endpoints.) Run
   `live_check.bat` again: it should say "OK for the bot".
5. **First real run:** during US market hours, run `live_dry_run.bat` to see the plan, then
   `live_trade.bat` and type the confirmation. Check the result in the Binance app and in
   `live/trades.csv`.
6. **Automatic (optional):** double-click `schedule_live.bat`. It asks you to type
   `ARM LIVE TRADING UP TO $50`, then creates the task. Set up before 23:45 on a weekday, it
   starts that same day. The PC must stay on or asleep (not shut down) with you signed in.
   To stop: `unschedule_live.bat`.

If your home IP address changes, Binance rejects the key (error -2015). Add the new IP to the
key's trusted list.

**What couldn't be tested without your account:** Binance has no stock sandbox. The stock order
code follows Binance's published API specification and is unit-tested, but the first real stock
order is its first real test. In particular, holdings should appear in your wallet as `EQ_<ticker>`
(per the docs); `live_check.bat` will show whether they do. Start with a small cap and watch the
first runs.

### The trade-picker AI live (`live.strategy: ai_spy`, `picker_live.py`)

It trades the one setting tested once on 2022-now ("Research: the one-time test" below), with the
settings in `ai_spy:` in `config.yaml`. Each trading day, at the first run after a US close:

1. **The year's model, made exactly like the test made it.** The first time it decides a day of
   year Y, it trains on every calm stock-day whose 10-day outcome was known before Y began, and
   calibrates its forecasts on year Y-1 (a helper model trained before Y-1 predicts Y-1). That
   takes about a minute, once a year; the model is saved in `live/ai_spy/` (with a `.json` of its
   facts) and reused all year. The pool's prices are brought up to the decision day first.
2. **A forecast for each stock it may pick** (the ~500-stock pool, $5+, typical daily move 3% or
   less): how much more than SPY it should make over the next 10 trading days.
3. **SPY or one pick.** 90% of the bot's money waits in SPY. It buys ONE stock only if its forecast
   beats SPY by more than 4 orders' fees plus 1% (about 2.9% at $50), holds it 10 trading days,
   then keeps it only while the AI still expects it to beat SPY; otherwise the money goes back to
   SPY. The plan shows the model's facts, the best 3 forecasts and the bar, and says why for
   each order. The day each holding was bought is saved in `live/state.json` (`ai_entry`).

**Limits:** `ai_spy.max_position_pct: 0.91` lets SPY or the one pick be up to 91% of the bot's
money in this mode only (as tested; chosen 2026-12-04). Every other risk limit is the same as for
the other strategies, **including the 20% kill switch**: in the test it would have sold
everything in June 2022 at about $40 and stopped, as it would have for SPY bought once.

**Switching from the dip rule:** the stocks the dip rule holds count as bought on the first
AI+SPY day: held 10 trading days, then kept only while the AI expects them to beat SPY. Until
they're sold there's no new pick and the leftover cash stays cash. If the dip rule already ran
that day, the AI starts with the next session.

**Try it first, without changing anything:** `python live_trade.py --strategy ai_spy` is a dry
run of the AI on your real balances (it sends nothing and refuses to combine with `--live`). To
switch, set `live.strategy: ai_spy` in `config.yaml` yourself; the schedule and arming stay as
they are. To switch back: `live.strategy: daily`.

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

## A daily bot (research: `research_daily.py`; trading: `live.strategy: daily` and the daily paper account)

`DipBuyStrategy` decides every trading day: buy a stock in a long-term uptrend (above its
200-day average) right after a sharp 1-2 day drop (2-day RSI under 10), sell it once it closes
back above its 5-day average. Up to 5 positions of 18% each. Textbook settings (Connors, 2008),
chosen before any test and not tuned. The same risk guard applies.

Universe for the wide test (`universe.py`): the 400 most traded (in dollars) of Binance's
fractional stocks plus the 100 most traded under $10, from Yahoo's screener (company shares only,
so no leveraged ETFs). Each day only stocks over $1 trading $10M+ a day may be bought.

Results (27 Nov 2026; costs as in `config.yaml` then, with NO stock fee: see "Binance's real stock fee"
below; win % = share of finished trades that made money):

| Period | Bot | Per year | Worst drop | Trades a week | Win % | SPY per year |
|---|---|---|---|---|---|---|
| 2015-2021 | weekly, 9 symbols | 9.3% | -21.9% (kill switch 2019) | 0.7 | 80% | 16.8% |
| 2015-2021 | daily, 9 symbols | 5.7% | -15.1% | 2.4 | 66% | 16.8% |
| 2015-2021 | daily, 498 stocks | 3.9% | -22.9% (kill switch Nov 2018) | 5.9 | 64% | 16.8% |
| 2015-2021 | daily, 498 stocks, 2x costs | 0.0% | -20.3% (kill switch Jul 2018) | 5.2 | 60% | 16.8% |
| 2022-now, fresh | daily, 9 symbols | 4.2% | -13.6% | 2.6 | 65% | 10.1% |
| 2022-now, fresh | daily, 498 stocks | 9.9% | -20.9% (kill switch Mar 2025) | 7.3 | 61% | 10.1% |
| 2022-now, fresh | daily, 498 stocks, 2x costs | 3.1% | -21.2% (kill switch Mar 2025) | 7.3 | 59% | 10.1% |

What it says: the daily bot wins about 6 trades in 10, but each win is small (+0.2% to +0.5% per
trade on average) and it didn't beat holding SPY. With many stocks, a market-wide sell-off makes
every stock "dip" at once, so it fills all 5 slots with falling stocks: that's what hit the 20%
kill switch. It is sensitive to costs (double the slippage and most of the profit goes). And the
wide-universe numbers are too good: the list only holds stocks that still exist and trade a lot
today (survivorship bias). Only paper trading from now on is a fair test.

## Research: checking every hour (`research_hourly.py`, nothing here trades)

Hourly prices exist for only the last ~2 years (Yahoo keeps 730 days), all inside the
out-of-sample period, so nothing was tuned: textbook settings, fixed before running. 500 stocks
(crypto left out), $1,000, the same costs and risk limits; the 10-orders-a-day limit counts over
the whole day. A decision uses the price at the end of an hour and fills at the next hour's open.

- **daily:** the current bot (decides from the closing prices, trades the next morning).
- **daily-hourly:** the same rule checked every hour with the price at that moment.
- **hourly:** the same rule on hour bars (2-hour RSI, 200-hour and 5-hour averages).

Results, 15 Jan 2025 - 25 Nov 2026 (SPY: +11.9% a year, worst drop -18.8%):

| Bot | Per year | Worst drop | Trades a week | Win % | Avg trade | Days held | Kill switch |
|---|---|---|---|---|---|---|---|
| daily | -7.7% | -20.9% | 0.9 | 48% | -1.78% | 6.4 | Mar 2025 |
| daily-hourly | +10.8% | -20.5% | 9.5 | 64% | +0.27% | 4.7 | Mar 2026 |
| hourly | -6.5% | -19.6% | 12.7 | 53% | -0.11% | 1.2 | Jul 2025 (order limit hit on 106 days) |
| daily-hourly, 2x costs | +4.7% | -19.9% | 9.1 | 62% | +0.14% | 4.7 | Mar 2026 |
| *kill switch off (research only):* daily | -7.6% | -26.5% | 11.0 | 58% | -0.09% | 6.3 | - |
| *kill switch off:* daily-hourly | +3.5% | -34.6% | 14.6 | 63% | +0.08% | 4.8 | - |
| *kill switch off:* hourly | -22.1% | -46.7% | 48.1 | 54% | -0.11% | 1.2 | - |

What it says: checking the daily rule every hour did best of the three. Most of the gain comes
from buying the dip during the day it happens instead of the next morning; selling the same day
was rare (2% of trades). Its +10.8% is partly luck: the kill switch stopped it in March 2026,
just before more losses (without it: +3.5% a year and a -34.6% drop). The hourly rule loses money
(too many trades, costs, the order limit). None beat simply holding SPY. Two years is short, and
the survivorship bias of the wide list still applies.

## Research: Binance's real stock fee at $50 (`research_fees.py`, nothing here trades)

The research above assumed Binance Stocks charges no fee. In fact every real order paid **at least
$0.17** (0.05% above $340), so `config.yaml` now says so and every backtest charges it. On a $9
order that is 1.9% each way, 3.8% for a buy plus a sell; the rule's average trade earned +0.16%.

The same rule, 500 stocks, $50, only 2015-2021 (2022-now stays unseen for later honest tests):

| Bot | Per year | $50 became | Worst drop | Win % | Avg trade | Fees paid | Kill switch |
|---|---|---|---|---|---|---|---|
| 5 stocks of $9, fee $0 (old research) | +3.9% | $63.49 | -22.9% | 64% | +0.16% | $0.00 | Nov 2018 |
| 5 stocks of $9, real fee (live now) | -4.1% | $38.56 | -22.9% | 10% | -3.41% | $13.94 | Dec 2015 |
| 3 stocks of $15, real fee | -3.6% | $39.87 | -20.8% | 18% | -1.91% | $12.92 | Jan 2016 |
| 2 stocks of $22, real fee | -3.2% | $40.77 | -20.1% | 31% | -1.56% | $9.52 | Jan 2016 |
| 1 stock of $45, real fee | -2.9% | $41.54 | -20.2% | 39% | -1.65% | $5.61 | Jan 2016 |

SPY over the same years: +16.8% a year. What it says: at $50 the fee eats every version of this
rule. All four hit the 20% kill switch within 2-3 months and then sat in cash (so "per year" is
mostly that first loss). Fewer, bigger positions lose less, but still lose: even one $45 stock pays
0.75% per buy + sell, several times the rule's average trade. A bot this size has to trade far less
often and only when the expected move is well above the fee.

## Research: the trade-picker AI (`picker.py`, `research_picker.py`, nothing here trades)

A model trained only on trading data: for every stock it may buy, every day, it predicts the gain
over the next 5, 10 or 20 trading days from 27 measurements taken at the close (returns over 1 day
to 1 year, RSI, distance from moving averages, volatility, 1-year high/low, volume, the market's
trend and breadth). Gradient-boosted trees (scikit-learn), cautious fixed settings. The bot buys
only when the predicted gain beats the round trip (two $0.17 fees + slippage: 0.96% on $45) by 0%
or 1% more. Walk-forward inside 2015-2021: each test year (2018-2021) is predicted by a model
trained only on earlier years. $50, real fee; 2022-now still unseen.

- **Prediction skill is weak:** rank correlation between predicted and actual gains +0.003 to
  +0.033 in 2018-2020 (0 = no skill), and negative in 2021 (-0.023 to -0.039).
- **With your 20% kill switch,** every AI version was stopped in 2018 after 2-12 orders and ended
  with $39.60-$48.56. One or two volatile stocks fall 20% easily.
- **Without it (research only),** results swing wildly between near-identical settings:

| Bot (no kill switch) | $50 became | Per year | Worst drop | Trades |
|---|---|---|---|---|
| AI: hold 5 days, 1 stock | $294.30 | +55.9% | -79.8% | 80 orders |
| AI: hold 5 days, 2 stocks | $46.58 | -1.8% | -57.4% | 132 orders |
| AI: hold 10 days, 1 stock | $32.29 | -10.4% | -59.0% | 45 orders |
| AI: hold 20 days, 2 stocks | $118.21 | +24.0% | -33.6% | 65 orders |
| plain dip rule, 1 stock | $9.99 | -33.2% | -92.0% | 334 orders |
| SPY, bought once | about $94 | +17.3% | -33.7% | 1 order |

What it says: the AI mostly learned "buy the most volatile, beaten-down stocks". The winners come
from a few lottery-ticket trades in the 2020-21 frenzy (PLUG +178%, PDD +133%, FCEL +102%, MRNA,
TSLA); without its 5 best trades the 20-day version lost money. That pattern looks far better here
than it was, because the stock list holds only today's survivors: the volatile stocks that went
to zero are missing. Not good enough to spend the unseen 2022-now years on.

## Research: the trade-picker AI, version 2: risk-aware, parked in SPY (`research_picker_spy.py`)

Changes, fixed before running: it learns how much each stock beats **SPY** over the holding
period **per unit of the stock's risk** (its typical move over those days); only calm stocks are
learned from and bought ($5+, typical daily move at most 3%: 83% of stock-days); money that isn't
in a pick sits in **SPY** (`SpyParkedPicker`), and a pick must be expected to beat SPY by more than
leaving SPY and coming back costs (4 orders, about 1.9% on $45). Same walk-forward, 2018-2021, $50.

- **Skill is still weak but more consistent:** rank correlation positive in 11 of 12 test
  years x holding periods (+0.005 to +0.075). Holding 20 days, the model's favorite calm stock
  beat SPY in all 4 years, by +0.7% to +1.6% per 20 days before costs.
- **Its predictions are too optimistic:** the favorite almost always "clears" the 1.9% cost, yet
  on average beats SPY by less than that, so the cost filter barely filters yet.
- **The 20% kill switch stops everything, even SPY bought once** (March 2020, $50.36 at the
  end). In a crash like 2020 any bot holding stocks trips it. In real life you'd restart it; the
  replay just sits in cash afterwards.

| Without the kill switch (research only) | $50 became | Per year | Worst drop | Picks |
|---|---|---|---|---|
| SPY bought once (90% invested) | $85.96 | +14.5% | -28.5% | 0 |
| AI+SPY: hold 40 days, 1 pick | $206.58 | +42.6% | -28.0% | 11 |
| AI+SPY: hold 40 days, 2 picks | $177.10 | +37.2% | -37.8% | 27 |
| AI+SPY: hold 20 days, 2 picks, margin 1% | $107.55 | +21.1% | -36.3% | 25 |
| AI+SPY: hold 20 days, 1 pick | $96.29 | +17.8% | -52.5% | 19 |
| AI+SPY: hold 10 days, 1 pick, margin 1% | $56.10 | +2.9% | -79.4% | 24 |

10 of the 12 versions ended above SPY bought once. But there are few picks (11-35 in 4 years)
and one trade carries the best ones: Tencent Music (TME) bought in March 2020, +185%, is $124
of the 40-day bot's $170 of pick profits; without its 3 best picks it made +$12. Drops of 36-79%
in most versions. Survivorship bias still flatters it, less than version 1 (no lottery stocks).

## Research: calibrating the picker and choosing ONE setting (`research_picker_choose.py`)

**Calibration:** for each test year Y, a helper model trained before Y-1 predicts Y-1; comparing
its favorite picks' predicted and real gains over SPY says how much to shrink the forecasts
(never stretch or flip them), and year Y's forecasts are shrunk that way. Nothing from Y is used.

**The rule, written into the script before it ever ran:** a setting qualifies only if, replayed
over 2018-2021 without the kill switch, it beat "SPY bought once" in at least 3 of the 4 years
AND its picks still made money without their single best pick. The qualifier with the highest
median yearly lead wins; if none qualifies, hold SPY.

**Result: none qualifies.** Realistic forecasts rarely clear the 1.9% cost of leaving SPY and
coming back, and the picks that did trade beat SPY in at most 2 of 4 years. The best end values
($95.75, $92.66) come from versions that made 2-5 picks and otherwise just held SPY ($85.96).
The skill doesn't carry over from one year to the next: holding 40 days, the 2020 calibration saw
no skill (shrink x0) and that year the favorite beat SPY by +10.4%; the 2021 calibration trusted it
(x0.91) and the favorite then trailed SPY by 3.5%. That is what noise looks like.

What it says: with $50 and Binance's $0.17 minimum fee, nothing tested here (the dip rule in any
size, the first AI, the risk-aware AI) reliably beat just holding SPY in 2018-2021. You still
wanted a bot that trades and picks, so the version that did best without adding risk was fixed
and tested once on the unseen years (next section).

## Research: the one-time test on unseen years, 2022-now (`research_picker_final.py`)

Fixed **before** 2022-now was ever loaded: AI+SPY, hold 10 days, 1 pick, margin 1% (2018-2021:
$95.75 vs SPY's $85.96, same worst drop). Run once, exactly as a live bot would: each year's model
is trained only on earlier years and calibrated on the year before. $50, Binance's real fee,
2022-01-03 to 2026-12-02.

| bot | with your 20% kill switch | without it (research only) | worst drop (without) | orders | fees |
|---|---|---|---|---|---|
| SPY bought once | $40.09, stopped 2022-06-14 | $75.74 | -22.8% | 2 | $0.34 |
| AI+SPY (hold 10d, 1 pick) | $39.98, stopped 2022-06-14 | **$91.78** | -20.9% | 12 | $2.04 |
| dip rule (live now, 5 x $9) | $39.58, stopped 2022-01-26 | $26.96 | -46.1% | 116 | $19.72 |

Year by year without the kill switch, AI vs SPY: 2022 +0.1% vs -17.5%, 2023 +21.3% vs +23.2%,
2024 +21.0% vs +20.0%, 2025 +15.5% vs +15.0%, 2026 (to Dec 2) +8.2% vs +8.0%.

What it means:
- **The AI's whole lead is 2 picks, both in 2022:** IDXX (June 13 to July 27, +12%, +$4.33) and
  TER (October 13 to November 25, +34%, +$12.04). After that it held SPY for 4 years: the
  calibration saw no skill in 2022 and 2024 (forecasts x0 for 2023 and 2025), and in 2024 and
  2026 no forecast cleared the ~2.9% bar (4 orders' cost + the 1% margin). The small leads in
  2024-2026 come from holding slightly more or less cash than "SPY bought once", not from picks.
- 2 winning picks out of 2 is far too few to call skill: flipping a coin does that 1 time in 4.
- With the 20% kill switch all three stop in 2022 and end near $40: the AI was no safer than SPY.
- **The dip rule the live bot runs now** lost $23 of $50 in the first 3 months of 2022, $19.72 of
  it in fees; then its positions fell under Binance's $5 minimum order and it could no longer buy.
  With the kill switch it stops on 2022-01-26, after about 3 weeks.
- Survivorship bias (today's stock list) still flatters both stock-picking bots.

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

`python -m pytest` runs 185 tests (no internet, Ollama or Binance needed). The engine and risk guard tests check:

- **No lookahead:** the strategy only ever sees prices up to the decision day;
  replacing all prices after a day with random numbers changes nothing up to that
  day; every fill happens at the next day's open.
- **Cash never goes negative**, even with violent overnight jumps and high costs.
- **Limits hold after every rebalance**, with the real strategy and with a random
  strategy that asks for far too much, plus hand-made cases (prices drifting up until
  cash is under 5%, crypto creeping over 20%, a position $3 over its cap).
- **Kill switch:** sells everything the next day (including a $3 leftover), never
  buys again, and stays on after the state is saved and reloaded.

- **Fees:** a stock order pays Binance's $0.17 minimum or 0.05%, whichever is larger, and the
  fee fits in the cash.

The trade-picker AI tests check: rewriting every price, volume and SPY value after a day changes
none of that day's 27 features; the label is bought at the next open and sold `horizon` days
later; a model tested on a year is trained only on labels that ended before that year; it buys
only what beats the round-trip fee, holds for the horizon and keeps a stock (no new fees) while
it's still expected to rise; and the model really learns a planted pattern. Version 2: only
$5+ stocks with a typical daily move of 3% or less can be picked; the label is the gain over SPY
in units of the stock's typical move; money waits in SPY, a pick must beat SPY by more than 4
orders' cost, and SPY isn't traded while the picks stay the same. Calibration shrinks
over-confident forecasts to their real size, uses each day's top picks, caps huge outliers, and
never flips or stretches a forecast.

The live AI+SPY tests check: it uses exactly the setting tested once (10 days, 1 pick, 1% margin,
90% invested); only this mode may hold 91% in one symbol, and the kill switch and every other limit
are unchanged; the year's model learns only from outcomes known before that year and is calibrated
on the year before; it is trained once a year and reused (again if scikit-learn changes); only calm
$5+ stocks get a forecast; money waits in SPY until a forecast clears the bar; a pick is held 10
trading days across separate runs, then the money goes back to SPY; stocks bought before the switch
are judged like picks bought that day; the kill switch sells everything without asking the AI;
missing prices stop the run; it decides once a day; and `--strategy` works for dry runs only.

The paper trading tests check: when a day counts as finished (winter and summer time);
catching up 40 days in one run gives exactly the same accounts as 40 daily runs, and the
same values as calling the engine directly; running twice changes nothing; a missing price
waits; an impossible price jump or an unexplained price change stops the run; a 10-for-1
split keeps the account's value; dividends are paid after tax; the run lock; the task's
08:00 Kuwait start time.

The news and Llama tests check: Google News and Yahoo headlines are parsed to UTC times;
each headline is saved once; one failing news source doesn't stop collection; Llama's replies
are parsed safely (anything malformed counts as 0); a headline published after 20:00 UTC
only counts from the next day; and if Ollama is down or the news step breaks, the run
continues and the llama account trades like baseline.

The live trading tests (fake broker, fake network) check:
- **The gates:** a dry run sends nothing; no typed confirmation means nothing is sent; nothing
  happens when the US market is closed (night, before the open, weekends); each decision day is
  traded once.
- **Money limits:** the cap holds even with $100,000 in the account, and even after $10,000 of
  profits (proved by removing the check: the test then fails, with $9,142 bought on a $50 cap);
  buys never exceed the wallet's cash; every order respects the risk guard.
- **Whose holdings:** the bot never sells coins or shares it didn't buy, and follows the wallet
  if you sold some by hand.
- **Kill switch and open orders:** the kill switch sells everything; a stock order still open
  is counted once, when it finishes.
- **The Binance client:** the signature matches Binance's documented example; margin, futures,
  withdrawal, transfer and loan endpoints can't be called; the log never contains the key,
  secret or signature; orders are plain MARKET orders (stocks: dollar amount, `tokenize=false`);
  unsafe API keys are refused; quantities round down to the exchange's step.

## Roadmap

1. **Backtester + tests** ← done
2. **Paper trading:** `paper_trade.py` runs two fake accounts ("baseline" and
   "llama") on real prices, once a day from Windows Task Scheduler ← done
3. **Llama news analyst:** Ollama + llama3.1:8b scores headlines from -1 (bearish)
   to +1 (bullish) for the "llama" account ← done
4. **Fine-tuning:** QLoRA (Quantized Low-Rank Adaptation) on headlines labeled by what
   the price did over the next 5 trading days, on the RTX 4070 (12 GB VRAM, video
   memory). Used only if it beats the untuned model on held-out data.
5. **Live, small:** `live_trade.py` sends real orders through the Binance Stocks API
   and Binance spot, with a small capital cap. Off by default; only you turn it on ← built

**API key safety (Step 5):** create Binance keys with **withdrawals disabled** and
**IP restriction on**, and keep them in a `.env` file (never in the code, never in git).
