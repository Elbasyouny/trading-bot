I'm Mohammed, a computer engineering student in Kuwait. I want an AI trading bot that runs on my own Windows PC and trades US stocks plus a little crypto. It should trade with fake money first, then with my real Binance account once I decide. I understand the risks. Work in the folder C:\Users\Mohammed\trading-bot.

## My PC
- Windows desktop: RTX 4070 (12 GB VRAM, video memory), 32 GB RAM, Intel i5-13400F
- C: drive is a 1 TB NVMe SSD with about 700 GB free. Put everything there.
- Ollama is already installed (C:\Users\Mohammed\.ollama). Don't delete anything in .ollama or in C:\Users\Mohammed\projectsLLM.
- I have a VirtualBox Ubuntu VM, but it can't use the GPU, so don't train there. If GPU training needs Linux, use WSL2 (Windows Subsystem for Linux).

## Brokers
- **Binance for everything.**
  - Since June 2026, Binance sells real US stocks and ETFs (exchange-traded funds) to eligible non-US users. Trades are zero-commission, fractional shares start at $5, and orders are funded with USDT/USDC. Shares are bought through Nest Trading and held by Alpaca.
  - The Binance Stocks Trading API (/sapi/v1/equity/*) went live in July 2026: https://developers.binance.com/en/docs/products/stocks/introduction
  - That API has no sandbox for stocks and no REST endpoint for historical candles, so use Yahoo Finance (yfinance) for stock price history.
- **Crypto:** Binance spot (BTCUSDT, ETHUSDT). The Binance spot testnet can be used for testing.
- **Plain Binance Stocks only.** Never use stock perpetual futures, margin or leverage.
- **Ignore Zad** (my Kuwaiti stock app). It has no personal API.

## Starting code
Unzip trading-bot-v2-wip.zip into C:\Users\Mohammed\trading-bot, then read every file before changing anything. These files exist:
- **config.yaml:** the symbols (SPY, QQQ, AAPL, MSFT, NVDA, GOOGL, AMZN, BTCUSDT, ETHUSDT), Binance costs, strategy settings, risk limits, and the llm and paper sections.
- **data.py:** downloads daily prices (yfinance for stocks, Binance public klines for crypto), caches them as CSV, and makes fake demo prices.
- **strategy.py:** trend plus momentum. It holds a symbol only if price is above its 200-day average, the 50-day average is above the 200-day average, and the 6-month return is positive. It sizes positions by inverse volatility. Llama scores from -1 to +1 can veto or resize a buy, but never force one.
- **risk.py:** hard limits. Its state can be saved between runs.
  - at most 25% of the account in one symbol, and at most 20% in crypto in total
  - at least 5% cash, no leverage
  - a 3% loss in one day freezes buys the next day
  - a 20% drop from the peak triggers the kill switch: sell everything and stop
  - at most 10 orders a day, and no single order over $10,000
- **engine.py:** processes one trading day at a time: fill yesterday's orders at today's open, value the account at the close, and decide tomorrow's orders (weekly rebalance). The backtest and the paper trader share it.
- **backtest.py and run_backtest.py:** a report comparing in-sample results (before 2022), out-of-sample results (2022 on) and buy-and-hold SPY, plus a chart and a trades list.
- **news.py:** keeps a headline archive from Google News RSS and Yahoo. Untested on a real network.
- **llm.py:** scores headlines with Llama through Ollama's local REST API (http://localhost:11434/api/chat, JSON format, temperature 0) and caches the scores. It turns them into one daily score per symbol, using only headlines published before 20:00 UTC that day. Untested against a real Ollama.
- **README.md:** still describes phase 1 only. Update it.

The code was tested only on fake prices, in a sandbox without internet. paper_trade.py and the Windows launchers are NOT written yet.

## What to do, in order. Stop after each step, show me the results and wait for my OK.

### Step 1: setup and real backtest
1. Create a Python 3.11+ virtual environment (.venv) and install the requirements (add tzdata).
2. Run `python run_backtest.py --demo`, then `python run_backtest.py` on real data. Fix any bugs, such as yfinance format changes or Binance kline paging.
3. Show me the report, and be honest. If the bot doesn't beat buy-and-hold out-of-sample after costs, say so plainly. Never tune settings using the out-of-sample period.
4. Write pytest unit tests for the engine and risk guard:
   - no lookahead (no use of future prices)
   - cash never goes negative
   - limits hold after each rebalance
   - the kill switch sells everything and stops

### Step 2: paper trading (fake account, real prices)
Build paper_trade.py:
- **Two fake accounts,** each saved in paper/<name>/state.json:
  - "baseline": the strategy plus the risk guard
  - "llama": the same, plus Llama news scores weighted by llm.weight from the config

  Both start with the cash amount set in the config.
- **Each run:**
  - Download fresh prices.
  - Pass every complete trading day since the last run through engine.step_day, so missed days get caught up. On the very first run, only decide orders on the latest day.
  - Never process today's US session before it closes (4:15 pm New York time). Use zoneinfo with tzdata.
- **Outputs:** save trades.csv, equity.csv and a log file. Print a short daily summary comparing both accounts with buy-and-hold SPY since paper trading started.
- **One-click Windows launchers:**
  - setup.bat
  - run_backtest.bat
  - paper_trade.bat
  - check_llama.bat
  - status.bat, which prints both accounts at a glance
  - schedule_daily.bat, which creates a Task Scheduler task that runs daily at 08:00 Kuwait time and runs as soon as possible if a run was missed
  - unschedule.bat

### Step 3: Llama news analyst
1. Check that Ollama runs, then pull llama3.1:8b. If you find a better model that fits in 12 GB of VRAM, ask me before switching.
2. Run `python llm.py --test`, measure how fast scoring is on my GPU, and confirm news.py really gets headlines.
3. Add news collection and scoring to every paper run. If Ollama isn't running, the llama account should log it and continue without Llama scores, not crash.

### Step 4: fine-tune Llama for trading (only after Step 3 works)
- **Training set:** each example is a headline plus its symbol. Label it bullish, neutral or bearish from the 5-trading-day return after publication, measured against SPY (or against BTC for crypto). Use only information available at the time.
- **Data:** use our own growing archive. If it's too small, propose a public historical financial-news dataset with dates and tickers. Check its license and size and ask me before downloading.
- **Training:** fine-tune with QLoRA (Quantized Low-Rank Adaptation) on my RTX 4070, inside WSL2 if needed (for example Unsloth, or Hugging Face transformers + peft + bitsandbytes).
- **Evaluation:** split by time: train on older headlines and test on newer ones. Compare against the untuned model on that held-out period, both on accuracy and in a backtest using llm_weight. Switch the llama account to the fine-tuned model only if it does better on held-out data.
- **Export:** convert the model for Ollama (GGUF file plus a Modelfile) so llm.py can use it by name.

### Step 5: live trading with my Binance account (only when I say so, after weeks of paper results)
- **live_trade.py:** uses the same engine and risk guard, and sends real orders through the Binance Stocks API and the Binance spot API.
- **Live mode is OFF by default.** It runs only with an explicit `--live` flag plus a typed confirmation. It starts with a capital cap I set in the config, for example $200.
- **Before any real order:** first test with a read-only API key (balances only), then test crypto orders on the Binance spot testnet.
- **API keys:**
  - Keep them in a .env file. Never put them in code, print them or commit them to git, and add a .gitignore.
  - Tell me to create the keys with withdrawals DISABLED and IP restriction ON.
- **Never place a real order yourself, and never turn live mode on for me.** I start it myself.
- **Logging:** log every order and every response from Binance.

## How to work with me
- Explain things the way you would to a computer engineering student. Spell out every abbreviation the first time and say what it means.
- When you change code, show exactly what you added and what you deleted, where in the file, and why, not just the final code.
- The risk guard's limits are hard limits that the AI can never override. Don't loosen them without asking me.
- Use git in the project folder and commit after each step that works.
