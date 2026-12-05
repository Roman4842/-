"""Портфельний бектест зі СПІЛЬНИМ капіталом.

«Рукав» (sleeve) = монета + набір параметрів. Кілька рукавів можуть
торгувати одну монету з різними періодами (ансамбль). Розмір кожної нової
угоди рахується від поточного капіталу всього рахунку, поділеного на
кількість активних рукавів (монета вже торгується на цю дату).

Логіка виконання та витрати — як у backtest.run_backtest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE, Result, Trade
from strategy import Params, add_indicators, entry_signal, exit_signal, position_qty, trail_stop


@dataclass
class Sleeve:
    symbol: str
    params: Params
    weight: float = 1.0


def ensemble(symbol: str, base: Params, entry_lens=(20, 30, 55)) -> list[Sleeve]:
    """Кілька періодів каналу замість одного «найкращого» — менше залежності від параметрів."""
    out = []
    for n in entry_lens:
        p = Params(**{**base.to_dict(), "entry_len": n, "exit_len": max(5, n // 2)})
        out.append(Sleeve(symbol, p, 1.0 / len(entry_lens)))
    return out


def run_multi(
    data: dict[str, pd.DataFrame],
    sleeves: list[Sleeve],
    start_equity: float = 1000.0,
    start: str | None = None,
    end: str | None = None,
    bar_hours: float = 24.0,
    fee: float = TAKER_FEE,
    slippage: float = SLIPPAGE,
    funding_per_8h: float = FUNDING_PER_8H,
    mmr: float = 0.005,
) -> Result:
    """mmr — підтримувальна маржа Bybit (~0.5% номіналу): якщо в найгірший момент
    свічки капітал (cross margin) падає нижче неї — ліквідація всього рахунку."""
    funding_per_bar = funding_per_8h * bar_hours / 8.0
    ind = {}
    for i, s in enumerate(sleeves):
        d = add_indicators(data[s.symbol], s.params)
        ind[i] = d
    dates = sorted(set().union(*[set(data[s.symbol].index) for s in sleeves]))
    dates = pd.DatetimeIndex(dates)
    if end:
        dates = dates[dates < end]

    n = len(sleeves)
    side = np.zeros(n, int)
    qty = np.zeros(n)
    entry = np.zeros(n)
    stop = np.zeros(n)
    pending = np.zeros(n, int)
    pending_exit = np.zeros(n, bool)
    last_close = np.full(n, np.nan)
    open_trade: list[Trade | None] = [None] * n
    trades: list[Trade] = []
    cash = start_equity
    started = start is None
    eq_vals, eq_idx = [], []

    # швидкий доступ до рядків
    rows = {i: ind[i].to_dict("index") for i in range(n)}

    def close(i, px_raw, t, reason):
        nonlocal cash
        px = px_raw * (1 - slippage * side[i])
        pnl = side[i] * qty[i] * (px - entry[i]) - qty[i] * px * fee
        cash += pnl
        tr = open_trade[i]
        tr.exit_time, tr.exit_price, tr.reason = t, px, reason
        tr.pnl += pnl
        trades.append(tr)
        open_trade[i] = None
        side[i], qty[i] = 0, 0.0

    prev_rows: dict[int, dict] = {}
    worst = np.full(n, np.nan)
    liquidated = False
    for t in dates:
        if not started and t >= pd.Timestamp(start):
            started = True
            # капітал на старті тестового вікна нормуємо до start_equity
            # (позицій до старту не відкриваємо — див. нижче)
        active = [i for i in range(n) if t in rows[i]]
        # поточний капітал (mark-to-market по попередніх закриттях) для розміру угод
        mtm = cash + sum(side[i] * qty[i] * (last_close[i] - entry[i]) for i in range(n) if side[i] != 0)
        w_active = sum(sleeves[i].weight for i in active) or 1.0

        for i in active:
            r = rows[i][t]
            o, h, l, c = r["open"], r["high"], r["low"], r["close"]
            if pending_exit[i] and side[i] != 0:
                close(i, o, t, "exit_channel")
            pending_exit[i] = False
            if pending[i] != 0 and side[i] == 0 and mtm > 0 and started:
                pr = prev_rows[i]
                cap = mtm * sleeves[i].weight / w_active
                q = position_qty(cap, pr["close"], pr["atr"], sleeves[i].params)
                if q > 0:
                    side[i] = pending[i]
                    entry[i] = o * (1 + slippage * side[i])
                    qty[i] = q
                    fp = q * entry[i] * fee
                    cash -= fp
                    stop[i] = pr["close"] - side[i] * sleeves[i].params.stop_atr * pr["atr"]
                    open_trade[i] = Trade(int(side[i]), t, entry[i], q, pnl=-fp)
            pending[i] = 0
            if side[i] > 0 and l <= stop[i]:
                close(i, min(o, stop[i]), t, "stop")
            elif side[i] < 0 and h >= stop[i]:
                close(i, max(o, stop[i]), t, "stop")
            if side[i] != 0:
                f = qty[i] * c * funding_per_bar
                cash -= f
                open_trade[i].pnl -= f
            last_close[i] = c
            worst[i] = h if side[i] < 0 else l

        # найгірший момент свічки для всіх відкритих позицій одночасно (консервативно)
        openi = [i for i in range(n) if side[i] != 0]
        wpx = {i: (worst[i] if i in active else last_close[i]) for i in openi}
        w_eq = cash + sum(side[i] * qty[i] * (wpx[i] - entry[i]) for i in openi)
        if openi and w_eq <= mmr * sum(qty[i] * wpx[i] for i in openi):
            liquidated = True
            for i in openi:
                side[i], qty[i] = 0, 0.0
                tr = open_trade[i]; tr.exit_time, tr.reason = t, "LIQUIDATION"; tr.pnl = -abs(tr.pnl) - 1
                trades.append(tr); open_trade[i] = None
            cash = 0.0
        equity = cash + sum(side[i] * qty[i] * (last_close[i] - entry[i]) for i in range(n) if side[i] != 0)
        if equity <= 0:
            eq_vals.append(0.0)
            eq_idx.append(t)
            break
        if started:
            eq_vals.append(equity)
            eq_idx.append(t)

        for i in active:
            r = rows[i][t]
            if side[i] != 0:
                if exit_signal(pd.Series(r), side[i]):
                    pending_exit[i] = True
                else:
                    stop[i] = trail_stop(side[i], stop[i], pd.Series(r), sleeves[i].params)
            else:
                pending[i] = entry_signal(pd.Series(r), sleeves[i].params)
            prev_rows[i] = r

    for i in range(n):
        if side[i] != 0:
            close(i, last_close[i], eq_idx[-1], "end")
    if eq_vals:
        eq_vals[-1] = max(cash, 0.0)
    res = Result(pd.Series(eq_vals, index=pd.DatetimeIndex(eq_idx)), trades)
    res.liquidated = liquidated
    return res
