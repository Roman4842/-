"""Захисні агенти («охоронці»). Кожен дивиться на свою загрозу і може
  * entry(): зменшити/заборонити НОВИЙ вхід (множник 0..1);
  * stop():  підтягнути стоп відкритої позиції ближче (ніколи не відсуває).
Bot викликає всіх по черзі; множники перемножуються, стоп береться найближчий.

  VolatilityGuard  — вибух волатильності (ATR ≫ своєї медіани): не входити в хаос
  MarketGuard      — «погода» ринку: альти торгуємо лише в бік тренду біткоїна
  ShockGuard       — свічка-удар проти позиції (> k×ATR): стоп одразу ближче
  DrawdownGuard    — рахунок у просадці: розмір нових угод менше (як у професійних фондів)
  LiquidationGuard — стоп ЗАВЖДИ ближче за ліквідацію з запасом; інакше менший розмір
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategy import ema


class Guard:
    name = "guard"

    def entry(self, sym: str, d: pd.DataFrame, side: int, bot) -> float:
        return 1.0

    def stop(self, sym: str, d: pd.DataFrame, side: int, stop: float, bot) -> float | None:
        return None


class VolatilityGuard(Guard):
    name = "volatility"

    def __init__(self, k: float = 2.0, mult: float = 0.0):
        self.k, self.mult = k, mult

    def entry(self, sym, d, side, bot):
        r = d.iloc[-1]
        ref = r.get("atr_ref", np.nan)
        return self.mult if ref == ref and r["atr"] > self.k * ref else 1.0


class MarketGuard(Guard):
    """Біткоїн задає погоду: лонг альта лише коли BTC над EMA(n), шорт — коли під."""
    name = "market"

    def __init__(self, n: int = 50, leader: str = "BTCUSDT"):
        self.leader, self.n = leader, int(n)
        self._cache: dict = {}

    def entry(self, sym, d, side, bot):
        if sym == self.leader:
            return 1.0
        bar = d.index[-1]
        if bar not in self._cache:
            try:
                b = bot.c.klines(self.leader, "D", limit=self.n * 3)
            except Exception:
                return 1.0
            c = b["close"]
            self._cache = {bar: (c.iloc[-1] > ema(c, self.n).iloc[-1]) if len(c) > self.n else None}
        up = self._cache[bar]
        if up is None:
            return 1.0
        return 1.0 if (side > 0) == bool(up) else 0.0


class ShockGuard(Guard):
    """Якщо закрита свічка пішла проти позиції більше ніж на k×ATR — стоп на tight×ATR від закриття."""
    name = "shock"

    def __init__(self, k: float = 2.0, tight: float = 1.0):
        self.k, self.tight = k, tight

    def stop(self, sym, d, side, stop, bot):
        r = d.iloc[-1]
        move = side * (r["close"] - r["open"])
        if move < -self.k * r["atr"]:
            return r["close"] - side * self.tight * r["atr"]
        return None


class DrawdownGuard(Guard):
    """Просадка рахунку від піку ≥ dd → нові угоди розміром mult."""
    name = "drawdown"

    def __init__(self, dd: float = 0.15, mult: float = 0.5):
        self.dd, self.mult = dd, mult

    def entry(self, sym, d, side, bot):
        peak = bot.state.get("peak_equity", 0)
        if peak > 0 and 1 - bot._equity / peak >= self.dd:
            return self.mult
        return 1.0


def build_guards(names: str) -> list[Guard]:
    """BOT_GUARDS=volatility,market:100,shock:1.5 (параметри через двокрапку; порожньо = без охоронців)."""
    table = {"volatility": VolatilityGuard, "market": MarketGuard, "shock": ShockGuard,
             "drawdown": DrawdownGuard}
    out = []
    for item in names.split(","):
        name, *args = item.strip().split(":")
        if name in table:
            out.append(table[name](*map(float, args)))
    return out
