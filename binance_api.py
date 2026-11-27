"""A small Binance REST client for the live trader: spot (crypto) and the Stocks API (US equities).

Safety by construction:
  - It can only call the endpoints in ALLOWED: plain spot orders, Stocks API orders and quotes, and
    read-only account endpoints. Margin, futures, withdrawal and transfer endpoints are NOT in the
    list, so no bug elsewhere in the bot can reach them.
  - Every request and response is appended to a JSON-lines log. The API key (a header) and the
    signature are never written to it.
  - The keys come from the .env file (load_env) and are never printed.

Docs: spot https://developers.binance.com/docs/binance-spot-api-docs
      stocks https://developers.binance.com/en/docs/products/stocks/introduction
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from urllib.parse import urlencode

import requests

MAINNET = "https://api.binance.com"
SPOT_TESTNET = "https://testnet.binance.vision"     # fake money; spot (/api/v3) endpoints only

ALLOWED = {
    # spot market data
    ("GET", "/api/v3/time"), ("GET", "/api/v3/exchangeInfo"), ("GET", "/api/v3/ticker/price"),
    ("GET", "/api/v3/klines"),
    # spot account and plain spot orders (no margin: that is a different API)
    ("GET", "/api/v3/account"), ("POST", "/api/v3/order"),
    # read-only account information
    ("GET", "/sapi/v1/account/apiRestrictions"), ("POST", "/sapi/v1/asset/get-funding-asset"),
    # Stocks API: rules, quotes, plain stock orders, order status, splits/dividends
    ("GET", "/sapi/v1/equity/market/exchangeInfo"), ("GET", "/sapi/v1/equity/market/quote"),
    ("POST", "/sapi/v1/equity/order/place"), ("GET", "/sapi/v1/equity/order/detail"),
    ("GET", "/sapi/v1/equity/order/open-orders"), ("GET", "/sapi/v1/equity/corp-action"),
}
EQUITY_DONE = {"FILLED", "CANCELED", "EXPIRED", "REJECTED"}


class BinanceError(Exception):
    def __init__(self, http_status: int, code, msg: str):
        super().__init__(f"Binance error {code} (HTTP {http_status}): {msg}")
        self.http_status, self.code, self.msg = http_status, code, msg


def load_env(path: Path) -> dict:
    """Read KEY=VALUE lines from a .env file (comments and blank lines ignored)."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def floor_to_step(x: float, step: str) -> Decimal:
    """Round a quantity DOWN to the exchange's step size (never sell or buy more than intended)."""
    s = Decimal(step)
    return (Decimal(str(x)) / s).to_integral_value(rounding=ROUND_DOWN) * s


def fmt_decimal(d: Decimal) -> str:
    """'0.00012000' -> '0.00012' (Binance rejects exponents like 1E-5)."""
    text = format(d.normalize(), "f")
    return text if "." not in text else text.rstrip("0").rstrip(".") or "0"


class BinanceClient:
    def __init__(self, api_key: str | None, api_secret: str | None, base_url: str = MAINNET,
                 log_file: Path | None = None, session=None, clock=time.time):
        self._key, self._secret = api_key or None, api_secret or None
        self.base_url = base_url.rstrip("/")
        self.log_file = log_file
        self.session = session or requests.Session()
        self.clock = clock
        self.time_offset_ms = 0

    def __repr__(self) -> str:                                 # never show the keys
        return f"BinanceClient({self.base_url}, keys={'yes' if self._key else 'no'})"

    @property
    def has_keys(self) -> bool:
        return bool(self._key and self._secret)

    # ------------------------------------------------------------------ plumbing

    def sign(self, query: str) -> str:
        return hmac.new(self._secret.encode(), query.encode(), hashlib.sha256).hexdigest()

    def _log(self, entry: dict) -> None:
        if self.log_file is None:
            return
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **entry}
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def request(self, method: str, path: str, params: dict | None = None, signed: bool = False,
                api_key: bool = False):
        if (method, path) not in ALLOWED:
            raise PermissionError(f"{method} {path} is not on the bot's list of allowed Binance endpoints.")
        params = {k: v for k, v in (params or {}).items() if v is not None}
        if signed:
            if not self.has_keys:
                raise PermissionError("This needs an API key and secret in the .env file.")
            params["timestamp"] = int(self.clock() * 1000) + self.time_offset_ms
            params.setdefault("recvWindow", 10000)
        query = urlencode(params)
        logged = {"method": method, "path": path, "params": dict(params)}   # no signature, no key
        if signed:
            query += "&signature=" + self.sign(query)
        headers = {"X-MBX-APIKEY": self._key} if (signed or api_key) and self._key else {}
        url = f"{self.base_url}{path}" + (f"?{query}" if query else "")
        try:
            resp = self.session.request(method, url, headers=headers, timeout=30)
        except Exception as e:
            self._log({**logged, "error": repr(e)})
            raise
        text = resp.text
        try:
            data = json.loads(text) if text.strip() else None
        except ValueError:
            data = text
        self._log({**logged, "http_status": resp.status_code, "response": data})
        if resp.status_code >= 400 or (isinstance(data, dict) and "code" in data and "msg" in data
                                       and data["code"] not in (0, 200)):
            code = data.get("code") if isinstance(data, dict) else None
            msg = data.get("msg") if isinstance(data, dict) else str(data)[:300]
            raise BinanceError(resp.status_code, code, msg)
        return data

    def sync_time(self) -> None:
        """Binance rejects requests whose timestamp is off by more than recvWindow; use its clock."""
        server = self.request("GET", "/api/v3/time")["serverTime"]
        self.time_offset_ms = int(server - self.clock() * 1000)

    # ------------------------------------------------------------------ account (read-only)

    def api_restrictions(self) -> dict:
        """What this API key may do (withdrawals, IP restriction, futures, ...)."""
        return self.request("GET", "/sapi/v1/account/apiRestrictions", signed=True)

    def spot_balances(self) -> dict[str, float]:
        acct = self.request("GET", "/api/v3/account", {"omitZeroBalances": "true"}, signed=True)
        return {b["asset"]: float(b["free"]) for b in acct.get("balances", []) if float(b["free"]) > 0}

    def funding_balances(self) -> dict[str, float]:
        rows = self.request("POST", "/sapi/v1/asset/get-funding-asset", signed=True) or []
        return {r["asset"]: float(r["free"]) for r in rows if float(r.get("free", 0)) > 0}

    # ------------------------------------------------------------------ spot (crypto)

    def spot_rules(self, symbols: list[str]) -> dict[str, dict]:
        """Per symbol: base/quote asset, quantity step, minimum order value."""
        info = self.request("GET", "/api/v3/exchangeInfo", {"symbols": json.dumps(symbols, separators=(",", ":"))})
        out = {}
        for s in info["symbols"]:
            f = {x["filterType"]: x for x in s["filters"]}
            lot = f.get("MARKET_LOT_SIZE") or f.get("LOT_SIZE") or {}
            if float(lot.get("stepSize", 0)) == 0:
                lot = f.get("LOT_SIZE", {})
            notional = f.get("NOTIONAL") or f.get("MIN_NOTIONAL") or {}
            out[s["symbol"]] = {"base": s["baseAsset"], "quote": s["quoteAsset"],
                                "step": lot.get("stepSize", "0.00000001"), "min_qty": float(lot.get("minQty", 0)),
                                "min_notional": float(notional.get("minNotional", 5)),
                                "trading": s.get("status") == "TRADING"}
        return out

    def spot_klines(self, symbol: str, interval: str = "1m", limit: int = 60) -> list:
        """Candles: [open_time, open, high, low, close, volume, close_time, ...] (public market data)."""
        return self.request("GET", "/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})

    def spot_price(self, symbol: str) -> float:
        return float(self.request("GET", "/api/v3/ticker/price", {"symbol": symbol})["price"])

    def spot_market_order(self, symbol: str, side: str, quantity: str | None = None,
                          quote_qty: str | None = None, client_id: str | None = None) -> dict:
        """Plain spot MARKET order. BUY by USDT amount (quote_qty), SELL by coin quantity."""
        if side not in ("BUY", "SELL") or (quantity is None) == (quote_qty is None):
            raise ValueError("Give exactly one of quantity / quote_qty, and side BUY or SELL.")
        return self.request("POST", "/api/v3/order", {
            "symbol": symbol, "side": side, "type": "MARKET", "quantity": quantity,
            "quoteOrderQty": quote_qty, "newClientOrderId": client_id, "newOrderRespType": "FULL"},
            signed=True)

    # ------------------------------------------------------------------ stocks (US equities)

    def equity_rules(self, symbols: list[str]) -> dict[str, dict]:
        """Per stock: quantity step, minimum order, whether it trades now and in fractions.
        Many stocks: one call for Binance's whole list (~8,000) instead of one call each."""
        out, want = {}, set(symbols)
        if len(symbols) > 20:
            infos = [self.request("GET", "/sapi/v1/equity/market/exchangeInfo", {}, api_key=True)]
        else:
            infos = [self.request("GET", "/sapi/v1/equity/market/exchangeInfo", {"symbol": sym}, api_key=True)
                     for sym in symbols]
        for info in infos:
            for s in (info or {}).get("symbols", []):
                if s.get("symbol") not in want:
                    continue
                out[s["symbol"]] = {"step": s.get("stepSize", "0.000000001"), "min_qty": float(s.get("minQty", 0)),
                                    "min_notional": float(s.get("minNotional", 1)),
                                    "tradability": s.get("tradability", "NONE"),
                                    "fractionable": bool(s.get("fractionable", False))}
        return out

    def equity_quote(self, symbol: str) -> dict | None:
        return self.request("GET", "/sapi/v1/equity/market/quote", {"symbol": symbol}, api_key=True) or None

    def equity_market_buy(self, symbol: str, notional: str, quote_asset: str, wallet: str, client_id: str) -> dict:
        """Buy a dollar amount of a stock (fractional shares). tokenize=false: plain shares, not tokens."""
        return self.request("POST", "/sapi/v1/equity/order/place", {
            "symbol": symbol, "side": "BUY", "orderType": "MARKET", "notional": notional,
            "quoteAsset": quote_asset, "walletType": wallet, "tokenize": "false", "clientOrderId": client_id},
            signed=True)

    def equity_market_sell(self, symbol: str, quantity: str, quote_asset: str, client_id: str) -> dict:
        return self.request("POST", "/sapi/v1/equity/order/place", {
            "symbol": symbol, "side": "SELL", "orderType": "MARKET", "quantity": quantity,
            "quoteAsset": quote_asset, "clientOrderId": client_id}, signed=True)

    def equity_order_detail(self, order_id: str) -> dict:
        return self.request("GET", "/sapi/v1/equity/order/detail", {"orderId": order_id}, signed=True)

    def equity_wait(self, order_id: str, timeout_s: float = 90, poll_s: float = 2, sleep=time.sleep) -> dict:
        """Poll an order until it is FILLED / CANCELED / EXPIRED / REJECTED (or time runs out)."""
        deadline = self.clock() + timeout_s
        while True:
            detail = self.equity_order_detail(order_id)
            if detail.get("status") in EQUITY_DONE or self.clock() >= deadline:
                return detail
            sleep(poll_s)

    def equity_corp_actions(self, limit: int = 50) -> list[dict]:
        return (self.request("GET", "/sapi/v1/equity/corp-action", {"limit": limit}, signed=True) or {}).get("items", [])
