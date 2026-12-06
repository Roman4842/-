"""Тести: python -m pytest -q"""
import hashlib
import hmac
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from backtest import load_csv, run_backtest, run_portfolio  # noqa: E402
from bot import Bot, seconds_to_next_run  # noqa: E402
from bybit_client import BybitClient, round_step, sign  # noqa: E402
from strategy import Params, add_indicators, position_qty  # noqa: E402


def make_df(closes, spread=0.01):
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="D")
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame({
        "open": opens, "high": np.maximum(opens, closes) * (1 + spread),
        "low": np.minimum(opens, closes) * (1 - spread), "close": closes, "volume": 1.0,
    }, index=idx)


P = Params(entry_len=10, exit_len=5, trend_len=20, atr_len=10, stop_atr=3.0)


# ----------------------------------------------------------- індикатори / бектест
def test_no_lookahead():
    """Зміна майбутніх цін не повинна змінювати минулі індикатори і капітал."""
    df = load_csv("data/BTCUSDT_1d.csv", start="2019-01-01", end="2021-01-01")
    cut = 400
    a = add_indicators(df, P).iloc[:cut]
    df2 = df.copy()
    df2.iloc[cut:, :4] *= 3.0
    b = add_indicators(df2, P).iloc[:cut]
    pd.testing.assert_frame_equal(a, b)
    ea = run_backtest(df, P).equity.iloc[:cut]
    eb = run_backtest(df2, P).equity.iloc[:cut]
    pd.testing.assert_series_equal(ea, eb)


def test_flat_market_no_trades_only_cash():
    df = make_df([100.0] * 200, spread=0.0)
    r = run_backtest(df, P, start_equity=1000)
    assert r.trades == []
    assert r.equity.iloc[-1] == pytest.approx(1000)


def test_uptrend_long_profits_and_fees_charged():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 200, 100)]
    df = make_df(closes)
    r_free = run_backtest(df, P, fee=0, slippage=0, funding_per_8h=0)
    r_cost = run_backtest(df, P)
    assert r_free.trades and r_free.trades[0].side == 1
    assert r_free.equity.iloc[-1] > 1000
    assert r_cost.equity.iloc[-1] < r_free.equity.iloc[-1]  # витрати зменшують прибуток


def test_gap_through_stop_fills_at_open():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 130, 15)]
    df = make_df(closes)
    gap_day = df.index[-1] + pd.Timedelta(days=1)
    df.loc[gap_day] = [60.0, 61.0, 59.0, 60.0, 1.0]  # обвал з гепом
    r = run_backtest(df, P, fee=0, slippage=0, funding_per_8h=0)
    last = r.trades[-1]
    assert last.reason == "stop"
    assert last.exit_price == pytest.approx(60.0)  # гірша ціна, а не рівень стопу


def test_position_size_respects_risk_and_leverage():
    q = position_qty(1000, 100, 5, Params(stop_atr=2, risk_per_trade=0.01, max_leverage=10))
    assert q * 2 * 5 == pytest.approx(10)  # ризик = 1% від 1000
    q = position_qty(1000, 100, 0.01, Params(stop_atr=2, risk_per_trade=0.01, max_leverage=2))
    assert q * 100 == pytest.approx(2000)  # обмеження плечем


def test_strategy_profitable_out_of_sample():
    """Регресійний тест: на даних 2023+ (не використовувались при підборі) прибуток є."""
    from bot import PARAMS
    data = {s: load_csv(f"data/{s}_1d.csv", start="2017-01-01") for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]}
    m = run_portfolio(data, PARAMS, start="2023-01-01").metrics()
    assert m["total_return_%"] > 0 and m["profit_factor"] > 1.2 and m["max_dd_%"] > -20


# ----------------------------------------------------------------------- клієнт
def test_sign_matches_hmac():
    assert sign("secret", "abc") == hmac.new(b"secret", b"abc", hashlib.sha256).hexdigest()


def test_round_step():
    assert round_step(0.123456, "0.001") == pytest.approx(0.123)
    assert round_step(43123.77, "0.1") == pytest.approx(43123.7)
    assert round_step(5, "1") == 5


def test_klines_parsing_drops_open_candle():
    class S:
        def request(self, method, url, data=None, headers=None, timeout=None):
            class R:
                def raise_for_status(self): pass
                def json(self):
                    rows = [[str(1700000000000 + i * 86400000), "1", "2", "0.5", str(10 + i), "5", "0"] for i in range(3)]
                    return {"retCode": 0, "result": {"list": rows[::-1]}}
            return R()
    df = BybitClient(session=S()).klines("BTCUSDT")
    assert list(df["close"]) == [10.0, 11.0]  # відсортовано, остання (незакрита) відкинута


def test_signed_request_headers():
    captured = {}

    class S:
        def request(self, method, url, data=None, headers=None, timeout=None):
            captured.update(headers=headers, data=data)
            class R:
                def raise_for_status(self): pass
                def json(self): return {"retCode": 0, "result": {}}
            return R()
    c = BybitClient("KEY", "SECRET", session=S())
    c.market_order("BTCUSDT", 1, 0.01, stop_loss=50000)
    h = captured["headers"]
    expect = sign("SECRET", h["X-BAPI-TIMESTAMP"] + "KEY" + "5000" + captured["data"])
    assert h["X-BAPI-SIGN"] == expect
    assert '"side":"Buy"' in captured["data"] and '"stopLoss":"50000"' in captured["data"]


# -------------------------------------------------------------------------- бот
class FakeClient:
    def __init__(self, df, pos=None):
        self.df, self.pos, self.orders, self.stops = df, pos or {"side": 0, "size": 0, "stop": None, "entry": 0}, [], []

    funding = 0.0001
    def equity_usdt(self): return 3000.0
    def funding_rate(self, s): return self.funding
    def klines(self, *a, **k): return self.df
    def instrument(self, s): return {"qty_step": "0.001", "min_qty": 0.001, "tick": "0.1"}
    def position(self, s): return self.pos
    def set_leverage(self, *a): pass
    def market_order(self, *a, **k): self.orders.append((a, k))
    def set_stop(self, s, p): self.stops.append(p)


def test_bot_enters_long_on_breakout():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 120, 10)]
    fc = FakeClient(make_df(closes))
    bot = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None)
    acts = bot.step()
    assert acts[0]["action"] == "enter" and acts[0]["side"] == 1
    (sym, side, qty), kw = fc.orders[0]
    assert side == 1 and qty > 0 and kw["stop_loss"] < 120


def test_bot_dry_run_sends_nothing():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 120, 10)]
    fc = FakeClient(make_df(closes))
    Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None).step()
    assert fc.orders == [] and fc.stops == []


def test_bot_trails_stop_up_only():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 150, 30)]
    fc = FakeClient(make_df(closes), pos={"side": 1, "size": 1.0, "stop": 90.0, "entry": 110})
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None).step()
    assert acts[0]["action"] == "trail_stop" and fc.stops[0] > 90
    fc2 = FakeClient(make_df(closes), pos={"side": 1, "size": 1.0, "stop": 149.0, "entry": 110})
    acts = Bot(fc2, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None).step()
    assert acts[0]["action"] == "hold" and fc2.stops == []


def test_bot_exits_long_on_channel_break():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 150, 30), [120.0]]
    fc = FakeClient(make_df(closes), pos={"side": 1, "size": 2.0, "stop": 100.0, "entry": 110})
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None).step()
    assert acts[0]["action"] == "exit"
    (sym, side, qty), kw = fc.orders[0]
    assert side == -1 and qty == 2.0 and kw["reduce_only"] is True


def test_next_run_time():
    from datetime import datetime, timezone
    now = datetime(2026, 1, 1, 23, 0, tzinfo=timezone.utc)
    assert seconds_to_next_run(now) == pytest.approx(3600 + 120)


BREAKOUT = np.r_[np.full(40, 100.0), np.linspace(100, 120, 10)]


def test_bot_skips_entry_when_funding_too_expensive():
    fc = FakeClient(make_df(BREAKOUT))
    fc.funding = 0.002  # лонги платять 0.2% за 8 год
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None).step()
    assert acts[0]["action"] == "skip_funding" and fc.orders == []


def test_bot_is_idempotent_within_same_candle(tmp_path):
    fc = FakeClient(make_df(BREAKOUT))
    sf = str(tmp_path / "state.json")
    Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=sf).step()
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=sf).step()  # перезапуск
    assert len(fc.orders) == 1 and acts[0]["action"] == "already_done"


def test_bot_halts_new_entries_after_max_drawdown(tmp_path):
    import json
    sf = tmp_path / "state.json"
    sf.write_text(json.dumps({"last_bar": {}, "peak_equity": 10000.0, "halted": False}))
    fc = FakeClient(make_df(BREAKOUT))  # капітал 3000 => просадка 70%
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=str(sf)).step()
    kinds = [a["action"] for a in acts]
    assert "halt" in kinds and "skip_halted" in kinds and fc.orders == []


def test_live_bot_replay_matches_backtest():
    """Справжній код бота, прогнаний по історії на симуляторі біржі,
    робить ті самі угоди, що й бектест."""
    from bot import PARAMS
    from sim import replay
    df = load_csv("data/ETHUSDT_1d.csv", start="2019-01-01", end="2023-01-01")
    bt = run_backtest(df, PARAMS)
    ex, _ = replay({"ETHUSDT": df}, PARAMS, start="2019-01-01")
    a = [(t.entry_time, t.side, t.exit_time, t.reason) for t in bt.trades if t.reason != "end"]
    b = [(t.entry_time, t.side, t.exit_time, t.reason) for t in ex.trades]
    assert len(a) > 20 and a == b
    assert list(ex.equity_curve.values())[-1] == pytest.approx(bt.equity.iloc[-1], rel=1e-3)


def test_verify_reattaches_missing_stop(monkeypatch):
    import bot as botmod
    monkeypatch.setattr(botmod.time, "sleep", lambda s: None)
    fc = FakeClient(make_df(BREAKOUT))
    b = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None)
    b.verify = True
    fc.market_order = lambda *a, **k: fc.__dict__.update(pos={"side": 1, "size": 1.0, "stop": None, "entry": 120})
    acts = b.step()
    assert [a["action"] for a in acts] == ["stop_reattached", "enter"] and len(fc.stops) == 1


def test_verify_reports_unfilled_order(monkeypatch):
    import bot as botmod
    monkeypatch.setattr(botmod.time, "sleep", lambda s: None)
    fc = FakeClient(make_df(BREAKOUT))
    b = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None)
    b.verify = True
    acts = b.step()  # FakeClient не відкриває позицію => має бути помилка
    assert acts[0]["action"] == "error"


def test_preflight_flags_small_capital():
    from bot import preflight

    class C(FakeClient):
        def position_mode_ok(self, s): return True
        def equity_usdt(self): return 1.0
        def instrument(self, s): return {"qty_step": "0.001", "min_qty": 1.0, "tick": "0.1"}
    closes = np.r_[np.full(200, 100.0), np.linspace(100, 120, 10)]
    assert preflight(C(make_df(closes)), symbols=["BTCUSDT"]) is False


def test_trail_atr_cap_tightens_stop_when_volatility_explodes():
    from strategy import trail_stop
    row = pd.Series({"close": 100.0, "atr": 10.0, "atr_ref": 4.0})
    loose = trail_stop(-1, 1e9, row, Params(stop_atr=3, trail_atr_cap=0))
    tight = trail_stop(-1, 1e9, row, Params(stop_atr=3, trail_atr_cap=1.5))
    assert loose == pytest.approx(130.0) and tight == pytest.approx(118.0)


def test_http_errors_become_bybit_errors_and_dont_stop_other_symbols(monkeypatch):
    import requests as rq
    from bybit_client import BybitError
    import bybit_client
    monkeypatch.setattr(bybit_client.time, "sleep", lambda s: None)

    class S:
        def request(self, *a, **k):
            class R:
                status_code = 403
                def raise_for_status(self):
                    raise rq.HTTPError(response=self)
            return R()
    c = BybitClient(session=S())
    with pytest.raises(BybitError, match="403"):
        c.klines("BTCUSDT")

    class Half(FakeClient):  # одна монета падає, друга має оброблятись
        def klines(self, s, *a, **k):
            if s == "ETHUSDT":
                raise BybitError(-3, "HTTP 403")
            return self.df
    fc = Half(make_df(BREAKOUT))
    acts = Bot(fc, symbols=["ETHUSDT", "BTCUSDT"], params=P, dry_run=False, state_file=None).step()
    assert [a["action"] for a in acts] == ["error", "enter"]


def test_min_order_used_for_small_account_when_risk_allows():
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 120, 10)]

    class Small(FakeClient):
        def equity_usdt(self): return 6.0
        def instrument(self, s): return {"qty_step": "0.1", "min_qty": 0.1, "tick": "0.01", "min_notional": 5.0}
    p_hi = Params(**{**P.to_dict(), "risk_per_trade": 0.20, "max_leverage": 10})
    fc = Small(make_df(closes))
    acts = Bot(fc, symbols=["X1", "X2", "X3"], params=p_hi, dry_run=False, state_file=None).step()
    # розрахунковий розмір < 0.1, але ризик мінімального ордера ≤ 20% депозиту => вхід мінімальним
    assert acts[0]["action"] == "enter" and acts[0].get("note") == "min_order" and acts[0]["qty"] == pytest.approx(0.1)
    p_lo = Params(**{**P.to_dict(), "risk_per_trade": 0.001, "max_leverage": 10})
    acts = Bot(Small(make_df(closes)), symbols=["X1", "X2", "X3"], params=p_lo, dry_run=False, state_file=None).step()
    assert acts[0]["action"] == "skip_small"  # при малому ризику — пропуск
    acts = Bot(Small(make_df(closes)), symbols=["X1", "X2", "X3"], params=p_hi, dry_run=False, state_file=None,
               allow_min_order=False).step()
    assert acts[0]["action"] == "skip_small"


def test_min_notional_respected():
    closes = np.r_[np.full(40, 1.0), np.linspace(1.0, 1.2, 10)]

    class Cheap(FakeClient):
        def equity_usdt(self): return 1000.0
        def instrument(self, s): return {"qty_step": "1", "min_qty": 1, "tick": "0.0001", "min_notional": 5.0}
    acts = Bot(Cheap(make_df(closes)), symbols=[f"X{i}" for i in range(5)], params=Params(**{**P.to_dict(), "risk_per_trade": 0.001}),
               dry_run=False, state_file=None).step()
    a = acts[0]
    assert a["action"] == "enter" and a["qty"] * a["price"] >= 5.0


def test_new_listing_without_history_is_skipped():
    fc = FakeClient(make_df([100.0] * 5))
    acts = Bot(fc, symbols=["NEW"], params=P, dry_run=False, state_file=None).step()
    assert acts[0]["action"] == "no_data"


def test_limit_then_market_falls_back_to_market_for_unfilled_rest(monkeypatch):
    import bybit_client
    monkeypatch.setattr(bybit_client.time, "sleep", lambda s: None)
    calls = []

    class C(BybitClient):
        def _request(self, method, path, params=None, auth=False):
            calls.append((path, params))
            if path == "/v5/market/orderbook":
                return {"b": [["99.5", "1"]], "a": [["100.5", "1"]]}
            if path == "/v5/order/create":
                return {"orderId": "L1"}
            if path == "/v5/order/realtime":
                return {"list": [{"orderStatus": "PartiallyFilled", "cumExecQty": "0.3"}]}
            return {}
    c = C("k", "s")
    c.limit_then_market("BTCUSDT", 1, 1.0, stop_loss=90, qty_step="0.001", wait_sec=0)
    creates = [p for path, p in calls if path == "/v5/order/create"]
    assert creates[0]["orderType"] == "Limit" and creates[0]["timeInForce"] == "PostOnly" and creates[0]["price"] == "99.5"
    assert creates[1]["orderType"] == "Market" and float(creates[1]["qty"]) == pytest.approx(0.7)
    assert any(path == "/v5/order/cancel" for path, _ in calls)


def test_agents_observe_mode_does_not_change_trades():
    from agents import Coordinator, FearGreedAgent
    fc = FakeClient(make_df(BREAKOUT))
    coord = Coordinator([FearGreedAgent(lambda d: 95.0, "contrarian", mode="observe")], journal=None)
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None, coordinator=coord).step()
    assert acts[0]["action"] == "agents" and acts[0]["opinions"]["fear_greed"]["value"] == 95.0
    assert acts[1]["action"] == "enter"


def test_active_agent_can_veto_and_scale():
    from agents import Coordinator, FearGreedAgent
    coord = Coordinator([FearGreedAgent(lambda d: 95.0, "contrarian", mode="active")], journal=None)
    acts = Bot(FakeClient(make_df(BREAKOUT)), symbols=["BTCUSDT"], params=P, dry_run=False,
               state_file=None, coordinator=coord).step()
    assert acts[1]["action"] == "skip_agents"  # екстремальна жадібність => лонг заборонено
    base = Bot(FakeClient(make_df(BREAKOUT)), symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None).step()
    coord = Coordinator([FearGreedAgent(lambda d: 95.0, "half", mode="active")], journal=None)
    half = Bot(FakeClient(make_df(BREAKOUT)), symbols=["BTCUSDT"], params=P, dry_run=False,
               state_file=None, coordinator=coord).step()
    assert half[1]["qty"] == pytest.approx(base[0]["qty"] / 2, rel=0.01)


def test_agent_source_failure_does_not_break_trading():
    from agents import Coordinator, FearGreedAgent

    def boom(d):
        raise RuntimeError("api down")
    coord = Coordinator([FearGreedAgent(boom, mode="active")], journal=None)
    acts = Bot(FakeClient(make_df(BREAKOUT)), symbols=["BTCUSDT"], params=P, dry_run=False,
               state_file=None, coordinator=coord).step()
    assert acts[1]["action"] == "enter"


def test_coordinator_journal(tmp_path):
    from agents import Coordinator, FearGreedAgent, NewsAgent
    j = tmp_path / "j.csv"
    c = Coordinator([FearGreedAgent(lambda d: 9.0), NewsAgent(lambda d: -2.1)], journal=str(j))
    c.decide(pd.Timestamp("2026-12-05"))
    text = j.read_text()
    assert "fear_greed" in text and "news" in text and "COORDINATOR" in text


def test_backtest_gate_veto_blocks_entries():
    df = load_csv("data/BTCUSDT_1d.csv", start="2020-01-01", end="2022-01-01")
    veto = pd.DataFrame({"mult_long": 0.0, "mult_short": 0.0}, index=df.index)
    assert run_backtest(df, P, gate=veto).trades == []
    ones = pd.DataFrame({"mult_long": 1.0, "mult_short": 1.0}, index=df.index)
    assert len(run_backtest(df, P, gate=ones).trades) == len(run_backtest(df, P).trades)


def test_always_mode_enters_holds_and_exits():
    up = np.r_[np.full(30, 100.0), np.linspace(100, 115, 8)]
    fc = FakeClient(make_df(up))
    acts = Bot(fc, symbols=["BTCUSDT"], dry_run=False, state_file=None, mode="always", always_lev=2).step()
    a = acts[0]
    assert a["action"] == "enter" and a["side"] == 1 and a["mode"] == "always"
    assert a["qty"] == pytest.approx(3000 * 2 / 115, rel=0.01)       # капітал × плече
    assert a["stop"] == pytest.approx(115 * (1 - 0.25), rel=0.01)     # півдороги до ліквідації
    fc2 = FakeClient(make_df(up), pos={"side": 1, "size": 1.0, "stop": 80.0, "entry": 110})
    assert Bot(fc2, symbols=["BTCUSDT"], dry_run=False, state_file=None, mode="always").step()[0]["action"] == "hold"
    down = np.r_[up, np.linspace(114, 100, 6)]
    fc3 = FakeClient(make_df(down), pos={"side": 1, "size": 1.0, "stop": 80.0, "entry": 110})
    acts = Bot(fc3, symbols=["BTCUSDT"], dry_run=False, state_file=None, mode="always").step()
    assert acts[0]["action"] == "exit" and fc3.orders[0][1]["reduce_only"] is True


def test_margin_sizing_like_bybit_slider():
    class C(FakeClient):
        def available_usdt(self): return 100.0
    fc = C(make_df(BREAKOUT))
    p = Params(**{**P.to_dict(), "max_leverage": 25})
    acts = Bot(fc, symbols=["BTCUSDT"], params=p, dry_run=False, state_file=None,
               sizing="margin", margin_pct=0.10).step()
    a = acts[0]
    assert a["action"] == "enter" and a["qty"] * a["price"] == pytest.approx(100 * 0.10 * 25, rel=0.01)
    # стоп має бути ближче за ліквідацію (100/250 = 40% від ціни)
    assert (a["price"] - a["stop"]) / a["price"] < 0.40


def test_heat_cap_limits_total_risk_like_turtles():
    class C(FakeClient):
        def available_usdt(self): return 100.0
        def equity_usdt(self): return 100.0
    fc = C(make_df(BREAKOUT))
    p = Params(**{**P.to_dict(), "max_leverage": 25})
    free = Bot(fc, symbols=["BTCUSDT"], params=p, dry_run=True, state_file=None,
               sizing="margin", margin_pct=0.5).step()[0]
    capped = Bot(fc, symbols=["BTCUSDT"], params=p, dry_run=True, state_file=None,
                 sizing="margin", margin_pct=0.5, max_heat=0.05).step()[0]
    eq = fc.equity_usdt()
    assert capped["qty"] < free["qty"]
    assert capped["qty"] * (capped["price"] - capped["stop"]) <= 0.05 * eq * 1.03  # +округлення стопу до тіку


def test_guards_veto_entry_and_tighten_stop():
    from guards import Guard, build_guards

    class No(Guard):
        name = "no"
        def entry(self, *a): return 0.0
    fc = FakeClient(make_df(BREAKOUT))
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, guards=[No()]).step()
    assert acts[0]["action"] == "skip_guard"

    class Tight(Guard):
        name = "tight"
        def stop(self, sym, d, side, stop, bot): return d.iloc[-1]["close"] - side * 0.01
    pos = {"side": 1, "size": 1.0, "stop": 50.0, "entry": 100.0}
    fc = FakeClient(make_df(BREAKOUT), pos=pos)
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, guards=[Tight()]).step()
    assert any(a["action"] == "guard_stop" for a in acts)
    assert [g.name for g in build_guards("volatility:2.5:0.5,market:100,shock,drawdown")] == \
        ["volatility", "market", "shock", "drawdown"]


def test_threat_guard_detects_dangerous_news():
    from guards import ThreatGuard, threat_score
    calm = ["Bitcoin ETF inflows rise for third day", "Ethereum developers schedule upgrade"]
    scary = ["Binance halts withdrawals after $400M hack", "Quantum computer could break encryption of Bitcoin, researchers say"]
    assert threat_score(calm)[0] == 0
    sc, hits = threat_score(scary)
    assert sc >= 10 and len(hits) == 2
    fc = FakeClient(make_df(BREAKOUT))
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None,
               guards=[ThreatGuard(source=lambda: scary)]).step()
    assert any(a["action"] == "skip_guard" for a in acts)
    acts = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None,
               guards=[ThreatGuard(source=lambda: calm)]).step()
    assert acts[-1]["action"] == "enter"


def test_take_profit_partial_on_sim():
    import pandas as pd
    from sim import SimExchange
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    df = pd.DataFrame({"open": [100, 100, 110], "high": [101, 112, 111], "low": [99, 99, 109],
                       "close": [100, 110, 110], "volume": 1}, index=idx)
    ex = SimExchange({"X": df}, 1000.0, slippage=0.0, fee=0.0, maker_fee=0.0, funding_per_8h=0.0)
    ex.advance(idx[0]); ex.set_leverage("X", 2)
    ex.market_order("X", 1, 2.0, stop_loss=90)
    ex.take_profit("X", 1, 1.0, 108)
    ex.advance(idx[1])
    assert ex.pos["X"]["size"] == pytest.approx(1.0)
    assert ex.cash == pytest.approx(1000 + 8)          # +8 з половини позиції
    ex.market_order("X", -1, 1.0, reduce_only=True); ex.advance(idx[2])
    assert ex.pos["X"]["side"] == 0 and "X" not in ex.tp


def test_volume_mode_enters_on_volume_breakout_and_exits_by_time():
    import numpy as np
    import pandas as pd
    n = 200
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    close = np.linspace(100, 110, n)            # плавний ріст, денний тренд угору
    close[-1] = 120                             # пробій каналу
    vol = np.ones(n); vol[-1] = 10              # обсяг ×10
    h = pd.DataFrame({"open": close - 0.1, "high": close + 0.2, "low": close - 0.3, "close": close, "volume": vol}, index=idx)
    didx = pd.date_range("2025-08-01", periods=150, freq="D")
    d = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": np.linspace(50, 110, 150), "volume": 1}, index=didx)

    class C(FakeClient):
        def klines(self, s, interval="D", limit=300):
            return h if interval == "60" else d
    fc = C(h)
    b = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None, mode="volume", use_limit=False)
    b.verify = False
    a = b.step()[0]
    assert a["action"] == "enter" and a["side"] == 1 and a["stop"] < 120
    # позиція відкрита 120 годин → вихід за часом
    fc.pos = {"side": 1, "size": a["qty"], "stop": a["stop"], "entry": 120.0}
    b.state["last_bar"] = {}
    b.state["entry_bar"]["BTCUSDT"] = str(idx[-1] - pd.Timedelta(hours=119))
    a2 = b.step()[0]
    assert a2["action"] == "exit" and a2["reason"] == "time"


def test_volume_mode_skips_weak_breakout():
    import numpy as np
    import pandas as pd
    n = 200
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    close = np.linspace(100, 110, n); close[-1] = 110.6          # ледь вище каналу, маленьке тіло
    vol = np.ones(n); vol[-1] = 10
    h = pd.DataFrame({"open": close - 0.1, "high": close + 0.2, "low": close - 0.3, "close": close, "volume": vol}, index=idx)
    d = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": np.linspace(50, 110, 150), "volume": 1},
                     index=pd.date_range("2025-08-01", periods=150, freq="D"))

    class C(FakeClient):
        def klines(self, s, interval="D", limit=300):
            return h if interval == "60" else d
    b = Bot(C(h), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume",
            vol_min_body=2.05, vol_min_brk=1.02)
    assert b.step()[0]["action"] in ("flat", "skip_weak")


def test_self_learning_picks_params_once_per_month(monkeypatch):
    import numpy as np
    import pandas as pd
    import learner
    idx = pd.date_range("2026-01-01", periods=200, freq="h")
    close = np.linspace(100, 110, 200)
    h = pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.3, "close": close, "volume": 1.0}, index=idx)
    d = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": np.linspace(50, 110, 150), "volume": 1},
                     index=pd.date_range("2025-08-01", periods=150, freq="D"))

    class C(FakeClient):
        def klines(self, s, interval="D", limit=300):
            return h if interval == "60" else d
    calls = []
    monkeypatch.setattr(learner, "choose", lambda frames, months, **kw: calls.append(months) or ((72, 4.0, 1.39, 0.53), 12.5, 30))
    b = Bot(C(h), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume", learn_months=6)
    acts = b.step()
    assert acts[0]["action"] == "learn" and acts[0]["vol_n"] == 72 and acts[0]["month"] == "2026-01"
    assert (b.vol_n, b.vol_mult, b.vol_min_body, b.vol_min_brk) == (72, 4.0, 1.39, 0.53)
    b.state["last_bar"] = {}
    b.step()
    assert calls == [6]          # у тому ж місяці не перенавчається


def test_learner_choose_uses_only_past_and_min_trades():
    import learner
    import intraday as it
    df = it.load_h("BTCUSDT")
    df = df[df.index < "2024-07-01"]
    g, tot, cnt = learner.choose({"BTCUSDT": df}, 6)
    assert g in learner.GRID and cnt >= learner.MIN_TRADES


def test_consensus_mode_enters_on_cross_and_trails(monkeypatch):
    import numpy as np
    import pandas as pd
    import indicators
    n = 300
    idx = pd.date_range("2026-01-01", periods=n, freq="4h")
    close = np.linspace(100, 130, n)
    h = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0}, index=idx)
    score = np.zeros(n); score[-1] = 0.8                       # перетин порогу 0.7 угору
    monkeypatch.setattr(indicators, "votes", lambda df: pd.DataFrame({"a": score[-len(df):]}, index=df.index))

    class C(FakeClient):
        def klines(self, s, interval="D", limit=300):
            assert interval == "240"
            return h
    fc = C(h)
    b = Bot(fc, symbols=["BTCUSDT"], params=P, dry_run=False, state_file=None, mode="consensus", use_limit=False)
    b.verify = False
    a = b.step()[0]
    assert a["action"] == "enter" and a["side"] == 1 and a["stop"] < 130
    fc.pos = {"side": 1, "size": a["qty"], "stop": 100.0, "entry": 130.0}
    b.state["last_bar"] = {}
    a2 = b.step()[0]
    assert a2["action"] == "trail_stop" and a2["new"] > 100.0


def test_volume_zone_skips_breakout_into_empty_space():
    import numpy as np
    import pandas as pd
    n = 800
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    close = np.linspace(100, 110, n); close[-1] = 125          # пробій вище за ВЕСЬ 30-денний діапазон
    vol = np.ones(n); vol[-1] = 10
    op = close - 0.1; op[-1] = 110.0
    h = pd.DataFrame({"open": op, "high": close + 0.2, "low": close - 0.3, "close": close, "volume": vol}, index=idx)
    d = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": np.linspace(50, 110, 150), "volume": 1},
                     index=pd.date_range("2025-08-01", periods=150, freq="D"))

    class C(FakeClient):
        def klines(self, s, interval="D", limit=300):
            return h.tail(limit) if interval == "60" else d
    b = Bot(C(h), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume",
            zone_days=30, zone_out_mult=0.0)
    acts = b.step()
    assert any(a["action"] == "skip_zone" for a in acts)
    assert b._volume_ahead("BTCUSDT", -1, 105.0, 2.0) > 0      # униз — у торговану зону


def _breakout_setup():
    import numpy as np
    import pandas as pd
    n = 800
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    close = np.linspace(100, 110, n); close[-1] = 125
    vol = np.ones(n); vol[-1] = 10
    op = close - 0.1; op[-1] = 110.0
    h = pd.DataFrame({"open": op, "high": close + 0.2, "low": close - 0.3, "close": close, "volume": vol}, index=idx)
    d = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": np.linspace(50, 110, 150), "volume": 1},
                     index=pd.date_range("2025-08-01", periods=150, freq="D"))

    class C(FakeClient):
        def klines(self, s, interval="D", limit=300):
            return h.tail(limit) if interval == "60" else d
    return C(h)


def test_volume_news_against_skips_or_halves():
    seen = []
    b = Bot(_breakout_setup(), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume",
            news=lambda day: (seen.append(day), -0.3)[1], news_against_mult=0.0)
    acts = b.step()
    assert any(a["action"] == "skip_news" for a in acts)
    assert seen and seen[0].hour == 0                     # питає вчорашній день, без заглядання вперед
    b = Bot(_breakout_setup(), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume",
            news=lambda day: -0.3, news_against_mult=0.5)
    assert any(a["action"] == "news_against" for a in b.step())


def test_volume_news_missing_or_for_changes_nothing():
    for val in (None, 0.4):
        b = Bot(_breakout_setup(), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume",
                news=lambda day, v=val: v, news_against_mult=0.0)
        acts = b.step()
        assert not any(a["action"] in ("skip_news", "news_against") for a in acts)


def test_eodhd_news_network_error_returns_none(monkeypatch):
    import requests
    import bot as botmod
    def boom(*a, **k):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests, "get", boom)
    assert botmod.EodhdNews("x")("2026-01-01") is None


def test_circuit_breaker_blocks_after_streak_and_month_loss():
    b = Bot(_breakout_setup(), symbols=["BTCUSDT"], params=P, dry_run=True, state_file=None, mode="volume",
            cb_streak=2, cb_cool_h=24, cb_month=0.25)
    b._equity = 1000.0
    b._cb_update(1000.0)
    cb = b.state["cb"]
    cb["open"] = {"BTCUSDT": 1100.0}; cb["streak"] = 1          # друга збиткова угода закрилась
    b._cb_update(1000.0)
    assert b._cb_block() == "cooldown"
    cb["cool_until"] = None
    assert b._cb_block() is None
    b._equity = 700.0                                            # −30% від початку місяця
    assert b._cb_block() == "month"
    cb["mo_eq"] = 10 * b.c.equity_usdt()                         # step() бере капітал з біржі
    acts = b.step()
    assert any(a["action"] == "skip_cb" for a in acts)
