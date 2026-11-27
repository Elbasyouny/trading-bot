"""The wider universe list and the research script's trade pairing (no internet needed)."""
import pandas as pd

import universe
from research_daily import round_trips


class FakeClient:
    def __init__(self, symbols):
        self.symbols = symbols
        self.calls = []

    def request(self, method, path, params=None, api_key=False):
        self.calls.append((method, path))
        return {"symbols": self.symbols}


def test_binance_list_keeps_only_buyable_fractional_plain_stocks(tmp_path, monkeypatch):
    monkeypatch.setattr(universe, "UNIVERSE_DIR", tmp_path)
    client = FakeClient([
        {"symbol": "AAPL", "tradability": "BUY_SELL", "fractionable": True},
        {"symbol": "BRK.B", "tradability": "BUY_SELL", "fractionable": True},
        {"symbol": "WHOLE", "tradability": "BUY_SELL", "fractionable": False},     # whole shares only
        {"symbol": "HALTD", "tradability": "OFFMARKET", "fractionable": True},     # can't trade now
        {"symbol": "037ESC019", "tradability": "BUY_SELL", "fractionable": True},  # not a plain ticker
        {"symbol": "SKYD.WS", "tradability": "BUY_SELL", "fractionable": True},    # a warrant
    ])
    assert universe.binance_stocks(client) == ["AAPL", "BRK.B"]
    assert client.calls == [("GET", "/sapi/v1/equity/market/exchangeInfo")]     # read-only


def test_rank_matches_yahoo_names_and_sorts_by_dollar_volume(monkeypatch):
    screened = pd.DataFrame([
        {"yahoo": "F", "name": "Ford", "price": 12.0, "shares_a_day": 50e6, "dollar_volume": 600e6, "market_cap": 1},
        {"yahoo": "BRK-B", "name": "Berkshire", "price": 500.0, "shares_a_day": 4e6, "dollar_volume": 2e9, "market_cap": 1},
        {"yahoo": "NOTONBINANCE", "name": "X", "price": 5.0, "shares_a_day": 1e9, "dollar_volume": 5e9, "market_cap": 1},
    ])
    monkeypatch.setattr(universe, "screen_us_stocks", lambda log=print: screened)
    r = universe.rank(["F", "BRK.B"])
    assert list(r["symbol"]) == ["BRK.B", "F"]          # Binance's spelling, biggest dollar volume first


def test_round_trips_pair_buys_with_sells():
    t = pd.DataFrame([
        {"date": "2020-01-02", "symbol": "A", "side": "BUY", "qty": 10, "price": 10, "value": 100, "fee": 0},
        {"date": "2020-01-06", "symbol": "A", "side": "SELL", "qty": 10, "price": 11, "value": 110, "fee": 0},
        {"date": "2020-01-07", "symbol": "A", "side": "BUY", "qty": 5, "price": 20, "value": 100, "fee": 1},
        {"date": "2020-01-08", "symbol": "A", "side": "SELL", "qty": 5, "price": 19, "value": 95, "fee": 1},
    ])
    rt = round_trips(t)
    assert list(rt["pnl"].round(6)) == [10.0, -7.0]
    assert list(rt["days_held"]) == [4, 1]
