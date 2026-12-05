"""Торгова логіка: індикатори та сигнали.

Стратегія — трендова (time-series momentum) з пробоєм каналу Дончіана,
фільтром тренду по EMA та трейлінг-стопом по ATR. Розмір позиції
рахується від ризику на угоду (відсоток капіталу до стопу) з обмеженням
плеча.

Усі функції чисті: отримують DataFrame зі стовпцями open/high/low/close
(індекс — час, від старого до нового) і нічого не знають про біржу.
Тому одна й та сама логіка працює і в бектесті, і в живому боті.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class Params:
    entry_len: int = 20        # період каналу для входу (пробій max/min за N свічок)
    exit_len: int = 10         # період каналу для виходу
    trend_len: int = 100       # EMA-фільтр тренду: лонг лише над EMA, шорт лише під
    atr_len: int = 20
    stop_atr: float = 3.0      # початковий/трейлінг стоп = N * ATR
    risk_per_trade: float = 0.01   # частка капіталу, яку втрачаємо при спрацюванні стопу
    max_leverage: float = 2.0  # обмеження номіналу позиції відносно капіталу
    allow_short: bool = True
    # Обмеження ширини трейлінг-стопа: ATR для трейлінгу не більше trail_atr_cap x медіана ATR(100).
    # 0 = вимкнено. Захищає прибуток, коли волатильність вибухає (обвали/пампи).
    trail_atr_cap: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Згладжування Вайлдера
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def add_indicators(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Додає індикатори. Значення на рядку i розраховані ЛИШЕ з даних до i
    включно — рішення приймається по закриттю свічки i, виконання на
    відкритті i+1 (без заглядання в майбутнє)."""
    out = df.copy()
    out["ema"] = ema(out["close"], p.trend_len)
    out["atr"] = atr(out, p.atr_len)
    out["atr_ref"] = out["atr"].rolling(100, min_periods=20).median()
    # канал за попередні N свічок (без поточної), щоб пробій був справжнім
    out["hi_entry"] = out["high"].rolling(p.entry_len).max().shift(1)
    out["lo_entry"] = out["low"].rolling(p.entry_len).min().shift(1)
    out["hi_exit"] = out["high"].rolling(p.exit_len).max().shift(1)
    out["lo_exit"] = out["low"].rolling(p.exit_len).min().shift(1)
    return out


def entry_signal(row: pd.Series, p: Params) -> int:
    """+1 — лонг, -1 — шорт, 0 — нічого. Рахується по закритій свічці."""
    if np.isnan(row["ema"]) or np.isnan(row["atr"]) or np.isnan(row["hi_entry"]):
        return 0
    if row["close"] > row["hi_entry"] and row["close"] > row["ema"]:
        return 1
    if p.allow_short and row["close"] < row["lo_entry"] and row["close"] < row["ema"]:
        return -1
    return 0


def exit_signal(row: pd.Series, side: int) -> bool:
    """Вихід по протилежному каналу (по закриттю свічки)."""
    if side > 0:
        return bool(row["close"] < row["lo_exit"])
    if side < 0:
        return bool(row["close"] > row["hi_exit"])
    return False


def position_qty(equity: float, price: float, atr_value: float, p: Params) -> float:
    """Кількість монет: ризик = risk_per_trade * equity на відстані stop_atr*ATR,
    але номінал не більше max_leverage * equity."""
    if atr_value <= 0 or price <= 0 or equity <= 0:
        return 0.0
    stop_dist = p.stop_atr * atr_value
    qty_risk = equity * p.risk_per_trade / stop_dist
    qty_cap = equity * p.max_leverage / price
    return max(0.0, min(qty_risk, qty_cap))


def trail_stop(side: int, current_stop: float, row: pd.Series, p: Params) -> float:
    """Трейлінг-стоп лише підтягується в бік прибутку."""
    a = row["atr"]
    if p.trail_atr_cap > 0 and not np.isnan(row.get("atr_ref", np.nan)):
        a = min(a, p.trail_atr_cap * row["atr_ref"])
    if side > 0:
        return max(current_stop, row["close"] - p.stop_atr * a)
    return min(current_stop, row["close"] + p.stop_atr * a)
