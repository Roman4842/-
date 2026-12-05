"""Симулятор біржі Bybit для «прогону» СПРАВЖНЬОГО коду бота по історії.

SimExchange реалізує той самий інтерфейс, що й BybitClient, але замість
мережі використовує історичні свічки:
  * ринкові ордери виконуються на відкритті наступної свічки (+прослизання, комісія);
  * стоп-лос на «біржі» спрацьовує всередині свічки (або по відкриттю при гепі);
  * фандинг списується щодня.

Використання: python sim.py  — проганяє бота 2018–2026 і звіряє з бектестом.
"""
from __future__ import annotations

import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE, Trade


class SimExchange:
    def __init__(self, data: dict[str, pd.DataFrame], equity: float = 1000.0,
                 fee=TAKER_FEE, slippage=SLIPPAGE, funding_per_8h=FUNDING_PER_8H,
                 qty_step="0.000001", tick="0.0001", min_qty=0.0, specs: dict | None = None,
                 mmr: float = 0.005, maker_entry: bool = False, maker_fee: float = 0.0002):
        self.data = data
        self.cash = equity
        self.fee, self.slip, self.funding = fee, slippage, funding_per_8h * 3  # 3 виплати на добу
        self.qty_step, self.tick, self.min_qty = qty_step, tick, min_qty
        self.specs = specs or {}   # {symbol: {"qty_step","min_qty","tick","min_notional"}}
        self.mmr = mmr
        self.maker_entry, self.maker_fee = maker_entry, maker_fee  # вхід лімітним ордером (оптимістично: завжди виконано)
        self.liquidated = False
        self.skipped_small = 0
        self.lev: dict[str, float] = {}
        self.t: pd.Timestamp | None = None
        self.pos = {s: {"side": 0, "size": 0.0, "stop": None, "entry": 0.0} for s in data}
        self.orders: list[tuple] = []     # чекають відкриття наступної свічки
        self.trades: list[Trade] = []
        self.open_tr: dict[str, Trade] = {}
        self.equity_curve: dict[pd.Timestamp, float] = {}

    # ----------------------------------------------- інтерфейс BybitClient
    def klines(self, symbol, interval="D", limit=300):
        df = self.data[symbol]
        return df[df.index <= self.t].tail(limit)

    def instrument(self, symbol):
        return self.specs.get(symbol, {"qty_step": self.qty_step, "min_qty": self.min_qty,
                                       "tick": self.tick, "min_notional": 0.0})

    def available_usdt(self):
        used = sum(p["size"] * self._last_close(s) / self.lev.get(s, 1.0) for s, p in self.pos.items() if p["side"])
        return max(0.0, self.equity_usdt() - used)

    def equity_usdt(self):
        return self.cash + sum(self._unreal(s) for s in self.pos)

    def position(self, symbol):
        return dict(self.pos[symbol])

    def funding_rate(self, symbol):
        return self.funding / 3

    def set_leverage(self, symbol, lev):
        self.lev[symbol] = float(lev)

    def market_order(self, symbol, side, qty, stop_loss=None, reduce_only=False):
        sp = self.instrument(symbol)
        if not reduce_only and (qty < sp["min_qty"] or qty * self._last_close(symbol) < sp.get("min_notional", 0)):
            from bybit_client import BybitError
            raise BybitError(110094, "order below minimum")  # як справжня біржа
        if not reduce_only:
            # перевірка маржі (cross): сума початкових маржей ≤ капітал
            px = self._last_close(symbol)
            used = sum(p["size"] * self._last_close(s) / self.lev.get(s, 1.0) for s, p in self.pos.items() if p["side"])
            used += sum(q * self._last_close(s_) / self.lev.get(s_, 1.0) for (s_, sd, q, sl, ro) in self.orders if not ro)
            if used + qty * px / self.lev.get(symbol, 1.0) > self.equity_usdt():
                from bybit_client import BybitError
                raise BybitError(110007, "insufficient available balance")
        self.orders.append((symbol, side, qty, stop_loss, reduce_only))
        return {"orderId": f"sim-{len(self.orders)}"}

    def set_stop(self, symbol, stop_loss):
        self.pos[symbol]["stop"] = float(stop_loss)
        return {}

    # ----------------------------------------------------- рушій симуляції
    def _last_close(self, s):
        df = self.data[s]
        return float(df[df.index <= self.t]["close"].iloc[-1]) if self.t is not None and (df.index <= self.t).any() else 0.0

    def _unreal(self, s):
        p = self.pos[s]
        return p["side"] * p["size"] * (self._last_close(s) - p["entry"]) if p["side"] else 0.0

    def _close(self, s, px_raw, t, reason):
        p = self.pos[s]
        px = px_raw * (1 - self.slip * p["side"])
        pnl = p["side"] * p["size"] * (px - p["entry"]) - p["size"] * px * self.fee
        self.cash += pnl
        tr = self.open_tr.pop(s)
        tr.exit_time, tr.exit_price, tr.reason = t, px, reason
        tr.pnl += pnl
        self.trades.append(tr)
        self.pos[s] = {"side": 0, "size": 0.0, "stop": None, "entry": 0.0}

    def advance(self, t: pd.Timestamp):
        """Перейти до свічки t: виконати ордери на відкритті, стопи, фандинг."""
        self.t = t
        orders, self.orders = self.orders, []
        for sym, row in ((s, d.loc[t]) for s, d in self.data.items() if t in d.index):
            o, h, l, c = row["open"], row["high"], row["low"], row["close"]
            for (os_, side, qty, sl, ro) in [x for x in orders if x[0] == sym]:
                p = self.pos[sym]
                if ro:
                    if p["side"] == -side:
                        self._close(sym, o, t, "exit_channel")
                elif p["side"] == 0:
                    px = o if self.maker_entry else o * (1 + self.slip * side)
                    fee = qty * px * (self.maker_fee if self.maker_entry else self.fee)
                    self.cash -= fee
                    self.pos[sym] = {"side": side, "size": qty, "stop": sl, "entry": px}
                    self.open_tr[sym] = Trade(side, t, px, qty, pnl=-fee)
            p = self.pos[sym]
            if p["side"] and p["stop"] is not None:
                if p["side"] > 0 and l <= p["stop"]:
                    self._close(sym, min(o, p["stop"]), t, "stop")
                elif p["side"] < 0 and h >= p["stop"]:
                    self._close(sym, max(o, p["stop"]), t, "stop")
            p = self.pos[sym]
            if p["side"]:
                f = p["size"] * c * self.funding
                self.cash -= f
                self.open_tr[sym].pnl -= f
        # ліквідація (cross margin): найгірша ціна свічки нижче підтримувальної маржі
        openp = [s for s, p in self.pos.items() if p["side"] and t in self.data[s].index]
        if openp:
            worst = {s: (self.data[s].loc[t, "low"] if self.pos[s]["side"] > 0 else self.data[s].loc[t, "high"]) for s in openp}
            w_eq = self.cash + sum(self.pos[s]["side"] * self.pos[s]["size"] * (worst[s] - self.pos[s]["entry"]) for s in openp)
            if w_eq <= self.mmr * sum(self.pos[s]["size"] * worst[s] for s in openp):
                self.liquidated = True
                for s in openp:
                    tr = self.open_tr.pop(s); tr.exit_time, tr.reason = t, "LIQUIDATION"; self.trades.append(tr)
                    self.pos[s] = {"side": 0, "size": 0.0, "stop": None, "entry": 0.0}
                self.cash = 0.0
        if self.equity_usdt() <= 0:          # біржа не дає балансу піти в мінус: це ліквідація
            for sym_ in [x for x, p in self.pos.items() if p["side"]]:
                tr = self.open_tr.pop(sym_); tr.exit_time, tr.reason = t, "LIQUIDATION"; self.trades.append(tr)
                self.pos[sym_] = {"side": 0, "size": 0.0, "stop": None, "entry": 0.0}
            self.cash = 0.0
            self.liquidated = True
        self.equity_curve[t] = self.equity_usdt()


def replay(data: dict[str, pd.DataFrame], params, start: str, equity=1000.0, **sim_kw):
    """Прогнати справжній Bot день за днем. Повертає (SimExchange, Bot)."""
    import logging
    from bot import Bot
    logging.getLogger("bot").setLevel(logging.WARNING)
    ex = SimExchange(data, equity, **sim_kw)
    bot = Bot(ex, symbols=list(data), params=params, dry_run=False, state_file=None)
    dates = sorted(set().union(*[set(d.index) for d in data.values()]))
    for t in dates:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            bot.step()
    return ex, bot


if __name__ == "__main__":
    from backtest import Result, load_csv, run_backtest
    from bot import PARAMS
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        df = load_csv(f"data/{sym}_1d.csv", start="2017-06-01")
        bt = run_backtest(df[df.index >= "2017-06-01"], PARAMS)
        ex, _ = replay({sym: df}, PARAMS, start="2017-06-01")
        a = [(t.entry_time.date(), t.side, t.exit_time.date(), t.reason) for t in bt.trades if t.reason != "end"]
        b = [(t.entry_time.date(), t.side, t.exit_time.date(), t.reason) for t in ex.trades]
        same = sum(x == y for x, y in zip(a, b))
        print(f"{sym}: угод бектест {len(a)}, бот {len(b)}, збіглось {same}; "
              f"капітал бектест {bt.equity.iloc[-1]:.2f}, бот {list(ex.equity_curve.values())[-1]:.2f}")
