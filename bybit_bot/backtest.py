"""Реалістичний бектестер для USDT-перпетуалів Bybit.

Що враховано:
  * рішення по закриттю свічки, вхід/вихід на відкритті наступної (без lookahead);
  * комісія taker Bybit 0.055% з кожного боку;
  * прослизання (за замовчуванням 0.05% на ринковий ордер);
  * фандинг: консервативно ПЛАТИМО 0.01% кожні 8 год з номіналу незалежно
    від напряму (в реальності шорти часто отримують, тож це песимістично);
  * стоп-лос спрацьовує всередині свічки; якщо ціна відкрилась за стопом
    (геп) — виконання по гірших цінах відкриття;
  * якщо капітал падає до нуля — рахунок «згорів».
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy import (
    Params, add_indicators, entry_signal, exit_signal, position_qty, trail_stop,
)

TAKER_FEE = 0.00055
SLIPPAGE = 0.0005
FUNDING_PER_8H = 0.0001


@dataclass
class Trade:
    side: int
    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    pnl: float = 0.0
    reason: str = ""


@dataclass
class Result:
    equity: pd.Series
    trades: list[Trade] = field(default_factory=list)

    def metrics(self) -> dict:
        eq = self.equity
        if len(eq) < 2:
            return {}
        days = (eq.index[-1] - eq.index[0]).total_seconds() / 86400
        years = max(days / 365.25, 1e-9)
        total = eq.iloc[-1] / eq.iloc[0] - 1
        cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
        dd = (eq / eq.cummax() - 1).min()
        rets = eq.pct_change().dropna()
        periods_per_year = len(rets) / years
        sharpe = (rets.mean() / rets.std() * np.sqrt(periods_per_year)) if rets.std() > 0 else 0.0
        pnls = np.array([t.pnl for t in self.trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
        return {
            "total_return_%": round(total * 100, 1),
            "cagr_%": round(cagr * 100, 1),
            "max_dd_%": round(dd * 100, 1),
            "sharpe": round(float(sharpe), 2),
            "trades": len(pnls),
            "win_rate_%": round(len(wins) / len(pnls) * 100, 1) if len(pnls) else 0.0,
            "profit_factor": round(float(pf), 2),
            "years": round(years, 2),
        }


def run_backtest(
    df: pd.DataFrame,
    p: Params,
    start_equity: float = 1000.0,
    bar_hours: float = 24.0,
    fee: float = TAKER_FEE,
    slippage: float = SLIPPAGE,
    funding_per_8h: float = FUNDING_PER_8H,
    gate: pd.DataFrame | None = None,
) -> Result:
    """gate — множники агентів (mult_long, mult_short) по датах; 0 = заборона входу."""
    d = add_indicators(df, p)
    if gate is not None:
        g = gate.reindex(d.index).fillna(1.0)
        g_long, g_short = g["mult_long"].to_numpy(), g["mult_short"].to_numpy()
    pending_mult = 1.0
    funding_per_bar = funding_per_8h * bar_hours / 8.0

    cash = start_equity          # реалізований капітал
    side = 0
    qty = 0.0
    entry_px = 0.0
    stop = 0.0
    pending = 0                  # сигнал на вхід, що виконається на відкритті наступної свічки
    pending_exit = False
    trades: list[Trade] = []
    eq_curve = []

    idx = d.index
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))

    def close_position(px_raw: float, t, reason: str):
        nonlocal cash, side, qty
        px = px_raw * (1 - slippage * side)  # продаємо лонг нижче, відкуповуємо шорт вище
        pnl = side * qty * (px - entry_px) - qty * px * fee
        cash += pnl
        tr = trades[-1]
        tr.exit_time, tr.exit_price, tr.reason = t, px, reason
        tr.pnl += pnl
        side, qty = 0, 0.0

    for i in range(len(d)):
        t = idx[i]
        row = d.iloc[i]

        # 1) виконання відкладених ордерів на відкритті свічки
        if pending_exit and side != 0:
            close_position(o[i], t, "exit_channel")
        pending_exit = False

        if pending != 0 and side == 0 and cash > 0:
            prev = d.iloc[i - 1]
            q = position_qty(cash, prev["close"], prev["atr"], p) * pending_mult
            if q > 0:
                side = pending
                entry_px = o[i] * (1 + slippage * side)
                qty = q
                fee_paid = qty * entry_px * fee
                cash -= fee_paid
                stop = prev["close"] - side * p.stop_atr * prev["atr"]  # як у живому боті
                trades.append(Trade(side, t, entry_px, qty, pnl=-fee_paid))
        pending = 0

        # 2) стоп всередині свічки
        if side != 0:
            if side > 0 and l[i] <= stop:
                close_position(min(o[i], stop), t, "stop")
            elif side < 0 and h[i] >= stop:
                close_position(max(o[i], stop), t, "stop")

        # 3) фандинг за свічку
        if side != 0:
            f = qty * c[i] * funding_per_bar
            cash -= f
            trades[-1].pnl -= f

        # 4) оцінка капіталу по закриттю
        unreal = side * qty * (c[i] - entry_px) if side != 0 else 0.0
        equity = cash + unreal
        if equity <= 0:
            eq_curve.append(0.0)
            if side != 0:
                close_position(c[i], t, "liquidated")
            cash = 0.0
            # рахунок згорів — далі нічого не торгуємо
            eq_curve.extend([0.0] * (len(d) - i - 1))
            break
        eq_curve.append(equity)

        # 5) сигнали по закриттю свічки
        if side != 0:
            if exit_signal(row, side):
                pending_exit = True
            else:
                stop = trail_stop(side, stop, row, p)
        else:
            pending = entry_signal(row, p)
            if pending != 0 and gate is not None:
                pending_mult = g_long[i] if pending > 0 else g_short[i]
                if pending_mult <= 0:
                    pending = 0

    # закрити відкриту позицію на останній ціні для чесної статистики
    if side != 0:
        close_position(c[len(eq_curve) - 1], idx[len(eq_curve) - 1], "end")
        eq_curve[-1] = cash

    return Result(pd.Series(eq_curve, index=idx[: len(eq_curve)]), trades)


def load_csv(path: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    if start:
        df = df[df.index >= start]
    if end:
        df = df[df.index < end]
    return df


def run_portfolio(
    data: dict[str, pd.DataFrame], p: Params, start_equity: float = 1000.0,
    start: str | None = None, **kw,
) -> Result:
    """Капітал ділиться порівну між монетами (як окремі суб-рахунки),
    криві капіталу сумуються по спільній шкалі часу."""
    n = len(data)
    curves, trades = [], []
    for sym, df in data.items():
        r = run_backtest(df, p, start_equity / n, **kw)
        eq = r.equity
        if start:
            eq = eq[eq.index >= start]
            r.trades = [t for t in r.trades if t.entry_time >= pd.Timestamp(start)]
            eq = eq / eq.iloc[0] * (start_equity / n)
        curves.append(eq.rename(sym))
        trades += r.trades
    eq = pd.concat(curves, axis=1).sort_index().ffill()
    # монета, якої ще не існувало, тримає свою частку в кеші
    eq = eq.fillna(start_equity / n)
    return Result(eq.sum(axis=1), trades)
