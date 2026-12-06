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
                 mmr: float = 0.005, maker_entry: bool = False, maker_fee: float = 0.0002,
                 bar_hours: float = 24.0):
        self.data = data
        self.cash = equity
        self.fee, self.slip, self.funding = fee, slippage, funding_per_8h * bar_hours / 8  # фандинг за одну свічку
        self.bar_hours = bar_hours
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
        self.tp: dict[str, tuple] = {}     # reduce-only лімітки фіксації прибутку: sym → (id, side, qty, price)

    # ----------------------------------------------- інтерфейс BybitClient
    def klines(self, symbol, interval="D", limit=300):
        df = self.data[symbol]
        j = df.index.searchsorted(self.t, side="right")
        if interval == "D" and self.bar_hours < 24:   # денні свічки з дрібніших: лише завершені дні
            end = (self.t + pd.Timedelta(hours=self.bar_hours)).normalize()
            key = (symbol, end)
            if getattr(self, "_dcache", (None,))[0] != key:
                k = df.index.searchsorted(end)
                part = df.iloc[max(0, k - int((limit + 2) * 24 / self.bar_hours)):k]
                self._dcache = (key, part.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                                              "close": "last", "volume": "sum"}).dropna())
            return self._dcache[1].tail(limit)
        if interval == "240" and self.bar_hours < 4:   # 4-годинні з годинних: лише завершені
            done = (self.t + pd.Timedelta(hours=self.bar_hours)).floor("4h")
            key = (symbol, done)
            cache = self.__dict__.setdefault("_c4", {})
            if key not in cache:
                k = df.index.searchsorted(done)
                part = df.iloc[max(0, k - int((limit + 2) * 4 / self.bar_hours)):k]
                cache.clear() if len(cache) > 64 else None
                cache[key] = part.resample("4h").agg({"open": "first", "high": "max", "low": "min",
                                                      "close": "last", "volume": "sum"}).dropna()
            return cache[key].tail(limit)
        return df.iloc[max(0, j - limit):j]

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
        return self.funding * 8 / self.bar_hours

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

    def take_profit(self, symbol, pos_side, qty, price):
        oid = f"tp-{symbol}-{len(self.trades)}-{len(self.orders)}"
        self.tp[symbol] = (oid, pos_side, float(qty), float(price))
        return oid

    def cancel_order(self, symbol, order_id):
        if self.tp.get(symbol, (None,))[0] == order_id:
            del self.tp[symbol]

    def _tp_check(self, s, o, h, l):
        """Лімітка фіксації прибутку: виконується, якщо ціна торкнулась (maker, без прослизання)."""
        p, tp = self.pos[s], self.tp.get(s)
        if not tp:
            return
        if not p["side"] or p["side"] != tp[1]:
            if not p["side"]:
                del self.tp[s]          # біржа скасовує reduce-only без позиції
            return
        _, side, q, px = tp
        if (side > 0 and h >= px) or (side < 0 and l <= px):
            fill = max(o, px) if side > 0 else min(o, px)
            q = min(q, p["size"])
            pnl = side * q * (fill - p["entry"]) - q * fill * self.maker_fee
            self.cash += pnl
            self.open_tr[s].pnl += pnl
            p["size"] -= q
            del self.tp[s]
            if p["size"] <= 1e-12:
                tr = self.open_tr.pop(s); tr.exit_time, tr.exit_price, tr.reason = self.t, fill, "take_profit"
                self.trades.append(tr)
                self.pos[s] = {"side": 0, "size": 0.0, "stop": None, "entry": 0.0}

    def set_stop(self, symbol, stop_loss):
        self.pos[symbol]["stop"] = float(stop_loss)
        return {}

    # ----------------------------------------------------- рушій симуляції
    def _last_close(self, s):
        if self.t is None:
            return 0.0
        df = self.data[s]
        j = df.index.searchsorted(self.t, side="right")
        return float(df["close"].iat[j - 1]) if j else 0.0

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
            self._tp_check(sym, o, h, l)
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


# ---------------------------------------------------------------------------
# Суворіший симулятор за правилами Bybit (USDT-перпетуали, cross margin, VIP0)
# ---------------------------------------------------------------------------
# Підтримувальна маржа першого рівня ліміту ризику (малі позиції): BTC/ETH 0.5%, інші 1%.
BYBIT_MMR = {"BTCUSDT": 0.005, "ETHUSDT": 0.005}
BYBIT_MMR_DEFAULT = 0.01


class BybitSim(SimExchange):
    """Те саме, що SimExchange, плюс правила Bybit, які зазвичай з'їдають прибуток:
      * MMR по монеті (BTC/ETH 0.5%, решта 1%) і резерв комісії на закриття в ліквідації;
      * вартість ордера = початкова маржа + комісія відкриття + комісія закриття (як рахує Bybit);
      * якщо ліквідаційна ціна ближча за стоп — спершу ліквідація (стоп уже не врятує);
      * стоп-лос виконується ринковим ордером із додатковим прослизанням stop_slip;
      * лімітний вхід виконується як maker лише в частині випадків (maker_fill), решта — taker.
    """

    def __init__(self, *a, stop_slip: float = 0.001, maker_fill: float = 0.5, **kw):
        kw.setdefault("maker_entry", False)
        super().__init__(*a, **kw)
        self.stop_slip, self.maker_fill = stop_slip, maker_fill
        self._n_entries = 0

    def _mmr(self, s):
        return BYBIT_MMR.get(s, BYBIT_MMR_DEFAULT)

    def _maint(self, s, px):
        p = self.pos[s]
        return p["size"] * px * (self._mmr(s) + self.fee)   # MM + комісія на закриття

    def market_order(self, symbol, side, qty, stop_loss=None, reduce_only=False):
        if not reduce_only:
            px = self._last_close(symbol)
            cost = qty * px * (1 / self.lev.get(symbol, 1.0) + 2 * self.fee)
            used = sum(p["size"] * self._last_close(s) * (1 / self.lev.get(s, 1.0) + self.fee)
                       for s, p in self.pos.items() if p["side"])
            used += sum(q * self._last_close(s_) * (1 / self.lev.get(s_, 1.0) + 2 * self.fee)
                        for (s_, sd, q, sl, ro) in self.orders if not ro)
            if used + cost > self.equity_usdt():
                from bybit_client import BybitError
                raise BybitError(110007, "ab not enough for new order")
        return super().market_order(symbol, side, qty, stop_loss, reduce_only)

    def _close(self, s, px_raw, t, reason):
        if reason == "stop":   # стоп-маркет у швидкому русі
            px_raw *= (1 - self.stop_slip * self.pos[s]["side"])
        super()._close(s, px_raw, t, reason)

    def _liquidate_all(self, t):
        self.liquidated = True
        for s in [x for x, p in self.pos.items() if p["side"]]:
            tr = self.open_tr.pop(s); tr.exit_time, tr.reason = t, "LIQUIDATION"; self.trades.append(tr)
            self.pos[s] = {"side": 0, "size": 0.0, "stop": None, "entry": 0.0}
        self.cash = 0.0

    def advance(self, t):
        self.t = t
        orders, self.orders = self.orders, []
        rows = {s: d.loc[t] for s, d in self.data.items() if t in d.index}
        # 1) виконання ордерів на відкритті
        for sym, row in rows.items():
            o = row["open"]
            for (_, side, qty, sl, ro) in [x for x in orders if x[0] == sym]:
                p = self.pos[sym]
                if ro:
                    if p["side"] == -side:
                        super()._close(sym, o, t, "exit_channel")
                elif p["side"] == 0:
                    self._n_entries += 1
                    maker = self.maker_fill > 0 and (self._n_entries % round(1 / self.maker_fill) == 0)
                    px = o if maker else o * (1 + self.slip * side)
                    fee = qty * px * (self.maker_fee if maker else self.fee)
                    self.cash -= fee
                    self.pos[sym] = {"side": side, "size": qty, "stop": sl, "entry": px}
                    self.open_tr[sym] = Trade(side, t, px, qty, pnl=-fee)
        # 2) ліквідація чи стоп — що ближче (cross: решта позицій по відкриттю)
        openp = [s for s, p in self.pos.items() if p["side"] and s in rows]
        for s in openp:
            p = self.pos[s]
            if not p["side"]:
                continue
            others = sum(q["side"] * q["size"] * (rows[x]["open"] if x in rows else self._last_close(x)) - q["side"] * q["size"] * q["entry"]
                         for x, q in self.pos.items() if q["side"] and x != s)
            others_mm = sum(self._maint(x, rows[x]["open"] if x in rows else self._last_close(x))
                            for x, q in self.pos.items() if q["side"] and x != s)
            # cash + others + side*size*(L-entry) = size*L*(mmr+fee) + others_mm  →  L
            k = p["size"] * (self._mmr(s) + self.fee)
            num = others_mm - self.cash - others + p["side"] * p["size"] * p["entry"]
            den = p["side"] * p["size"] - k
            liq = num / den if den != 0 else None
            lo, hi = rows[s]["low"], rows[s]["high"]
            hit_liq = liq is not None and liq > 0 and ((p["side"] > 0 and lo <= liq) or (p["side"] < 0 and hi >= liq))
            st = p["stop"]
            stop_first = st is not None and ((p["side"] > 0 and st >= (liq or 0)) or (p["side"] < 0 and (liq is None or st <= liq)))
            if hit_liq and not stop_first:
                self._liquidate_all(t)
                break
        # 3) стопи і фандинг
        for sym, row in rows.items():
            o, h, l, c = row["open"], row["high"], row["low"], row["close"]
            p = self.pos[sym]
            if p["side"] and p["stop"] is not None:
                if p["side"] > 0 and l <= p["stop"]:
                    self._close(sym, min(o, p["stop"]), t, "stop")
                elif p["side"] < 0 and h >= p["stop"]:
                    self._close(sym, max(o, p["stop"]), t, "stop")
            self._tp_check(sym, o, h, l)
            p = self.pos[sym]
            if p["side"]:
                f = p["size"] * c * self.funding
                self.cash -= f
                self.open_tr[sym].pnl -= f
        # 4) найгірший момент свічки для всіх позицій разом
        openp = [s for s, p in self.pos.items() if p["side"] and s in rows]
        if openp:
            worst = {s: rows[s]["low"] if self.pos[s]["side"] > 0 else rows[s]["high"] for s in openp}
            w_eq = self.cash + sum(self.pos[s]["side"] * self.pos[s]["size"] * (worst[s] - self.pos[s]["entry"]) for s in openp)
            if w_eq <= sum(self._maint(s, worst[s]) for s in openp):
                self._liquidate_all(t)
        if self.equity_usdt() <= 0:
            self._liquidate_all(t)
        self.equity_curve[t] = self.equity_usdt()


class HourlyBybitSim(BybitSim):
    """Рішення бота — по денних свічках, а стопи/ліквідація/фандинг — година за годиною
    (як на біржі: стоп-маркет спрацьовує в ту годину, коли ціна торкнулась стопу)."""

    def __init__(self, data, hourly: dict[str, pd.DataFrame], *a, **kw):
        super().__init__(data, *a, **kw)
        self.h = {s: df for s, df in hourly.items()}

    def advance(self, t):
        hours = {s: h[(h.index >= t) & (h.index < t + pd.Timedelta(days=1))] for s, h in self.h.items()}
        if not all(len(x) for x in hours.values()):
            return super().advance(t)     # немає годинних даних — денна логіка
        self.t = t
        orders, self.orders = self.orders, []
        for sym in self.data:
            if t not in self.data[sym].index:
                continue
            o = hours[sym]["open"].iloc[0] if sym in hours else self.data[sym].loc[t, "open"]
            for (_, side, qty, sl, ro) in [x for x in orders if x[0] == sym]:
                p = self.pos[sym]
                if ro:
                    if p["side"] == -side:
                        SimExchange._close(self, sym, o, t, "exit_channel")
                elif p["side"] == 0:
                    self._n_entries += 1
                    maker = self.maker_fill > 0 and (self._n_entries % round(1 / self.maker_fill) == 0)
                    px = o if maker else o * (1 + self.slip * side)
                    fee = qty * px * (self.maker_fee if maker else self.fee)
                    self.cash -= fee
                    self.pos[sym] = {"side": side, "size": qty, "stop": sl, "entry": px}
                    self.open_tr[sym] = Trade(side, t, px, qty, pnl=-fee)
        n = min(len(x) for x in hours.values())
        last = {}
        for k in range(n):
            bar = {s: hours[s].iloc[k] for s in hours}
            for s, b in bar.items():
                p = self.pos.get(s)
                if p and p["side"] and p["stop"] is not None:
                    if p["side"] > 0 and b["low"] <= p["stop"]:
                        self._close(s, min(b["open"], p["stop"]), t, "stop")
                    elif p["side"] < 0 and b["high"] >= p["stop"]:
                        self._close(s, max(b["open"], p["stop"]), t, "stop")
                if p:
                    self._tp_check(s, b["open"], b["high"], b["low"])
                last[s] = b["close"]
            openp = [s for s in bar if self.pos[s]["side"]]
            if openp:
                worst = {s: bar[s]["low"] if self.pos[s]["side"] > 0 else bar[s]["high"] for s in openp}
                w_eq = self.cash + sum(self.pos[s]["side"] * self.pos[s]["size"] * (worst[s] - self.pos[s]["entry"]) for s in openp)
                if w_eq <= sum(self._maint(s, worst[s]) for s in openp):
                    self._liquidate_all(t)
                    break
            if k % 8 == 7:   # фандинг кожні 8 годин
                for s in openp:
                    if self.pos[s]["side"]:
                        f = self.pos[s]["size"] * bar[s]["close"] * self.funding / 3
                        self.cash -= f
                        self.open_tr[s].pnl -= f
        if self.equity_usdt() <= 0:
            self._liquidate_all(t)
        self.equity_curve[t] = self.equity_usdt()
