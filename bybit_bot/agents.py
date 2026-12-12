"""Агенти: кожен відповідає за своє джерело інформації і видає множники
розміру для нових лонгів/шортів (0 = заборона, 1 = без змін).

  TrendAgent       — сама стратегія (пробій каналу); генерує сигнал (strategy.py)
  FearGreedAgent   — індекс страху/жадібності ринку (alternative.me)
  NewsAgent        — тональність новин про крипту (GDELT)
  Coordinator      — збирає відповіді агентів, перемножує множники, пише звіт

Агент з mode="observe" лише записує свою оцінку в журнал і НЕ впливає на торгівлю.
Так нове джерело накопичує історію, поки не буде перевірене бектестом.
"""
from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

log = logging.getLogger("agents")


@dataclass
class Opinion:
    agent: str
    mult_long: float = 1.0
    mult_short: float = 1.0
    value: float | None = None
    note: str = ""


class Agent:
    name = "agent"
    mode = "active"  # "active" | "observe" | "off"

    def opinion(self, day: pd.Timestamp) -> Opinion:
        raise NotImplementedError


# ------------------------------------------------------------------ страх/жадібність
def fng_from_csv(path: str = "data/fear_greed.csv") -> Callable[[pd.Timestamp], float | None]:
    s = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")["value"].sort_index()

    def get(day: pd.Timestamp):
        day = pd.Timestamp(day).tz_localize(None).normalize()
        v = s[s.index <= day]
        return float(v.iloc[-1]) if len(v) and (day - v.index[-1]).days <= 3 else None
    return get


def fng_live(session=None) -> Callable[[pd.Timestamp], float | None]:
    """Поточне значення з api.alternative.me (без ключа)."""
    import requests
    s = session or requests.Session()
    cache: dict = {}

    def get(day: pd.Timestamp):
        if "v" not in cache:
            r = s.get("https://api.alternative.me/fng/?limit=1", timeout=15)
            r.raise_for_status()
            cache["v"] = float(r.json()["data"][0]["value"])
        return cache["v"]
    return get


class FearGreedAgent(Agent):
    """Режими (перевірені в research_agents.py):
      contrarian — не входити в лонг при екстремальній жадібності, у шорт при екстремальному страху
      follow     — лонги лише при настрої > 50, шорти лише < 50
      half       — проти екстремального настрою входити половинним розміром
    """
    name = "fear_greed"

    def __init__(self, source: Callable, rule: str = "contrarian", greed: float = 80, fear: float = 20,
                 mode: str = "active"):
        self.src, self.rule, self.greed, self.fear, self.mode = source, rule, greed, fear, mode

    def opinion(self, day):
        try:
            v = self.src(day)
        except Exception as e:  # джерело недоступне — не заважаємо торгівлі
            return Opinion(self.name, note=f"недоступно: {e}")
        if v is None:
            return Opinion(self.name, note="немає даних")
        ml = ms = 1.0
        if self.rule == "contrarian":
            ml = 0.0 if v >= self.greed else 1.0
            ms = 0.0 if v <= self.fear else 1.0
        elif self.rule == "follow":
            ml = 1.0 if v > 50 else 0.0
            ms = 1.0 if v < 50 else 0.0
        elif self.rule == "half":
            ml = 0.5 if v >= self.greed else 1.0
            ms = 0.5 if v <= self.fear else 1.0
        label = ("Екстремальний страх" if v < 25 else "Страх" if v < 46 else "Нейтрально" if v < 55
                 else "Жадібність" if v < 76 else "Екстремальна жадібність")
        return Opinion(self.name, ml, ms, v, label)


# --------------------------------------------------------------------------- новини
def gdelt_tone_live(query: str = "bitcoin OR cryptocurrency", session=None) -> Callable:
    """Середня тональність новин за останні 24 год з GDELT (без ключа).
    Тональність GDELT: від'ємна = негатив, додатна = позитив (зазвичай від -5 до +3)."""
    import requests
    s = session or requests.Session()
    cache: dict = {}

    def get(day):
        if "v" not in cache:
            r = s.get("https://api.gdeltproject.org/api/v2/doc/doc",
                      params={"query": query, "mode": "timelinetone", "format": "json", "timespan": "1d"},
                      timeout=20)
            r.raise_for_status()
            pts = r.json()["timeline"][0]["data"]
            vals = [p["value"] for p in pts if p.get("value") is not None]
            cache["v"] = sum(vals) / len(vals) if vals else None
        return cache["v"]
    return get


class NewsAgent(Agent):
    """За замовчуванням ЛИШЕ спостерігає: історії тональності для бектесту поки немає.
    Правило на майбутнє (rule="panic"): не відкривати лонги при дуже негативних новинах,
    шорти — при дуже позитивних."""
    name = "news"

    def __init__(self, source: Callable, mode: str = "observe", neg: float = -3.0, pos: float = 1.5):
        self.src, self.mode, self.neg, self.pos = source, mode, neg, pos

    def opinion(self, day):
        try:
            v = self.src(day)
        except Exception as e:
            return Opinion(self.name, note=f"недоступно: {e}")
        if v is None:
            return Opinion(self.name, note="немає даних")
        ml = 0.0 if v <= self.neg else 1.0
        ms = 0.0 if v >= self.pos else 1.0
        return Opinion(self.name, ml, ms, round(v, 3), "негатив" if v < 0 else "позитив")


# ---------------------------------------------------------------------- координатор
@dataclass
class Coordinator:
    agents: list[Agent] = field(default_factory=list)
    journal: str | None = "agents_journal.csv"   # щоденний запис думок усіх агентів

    def decide(self, day: pd.Timestamp) -> tuple[float, float, list[Opinion]]:
        ml = ms = 1.0
        ops = []
        for a in self.agents:
            if a.mode == "off":
                continue
            op = a.opinion(day)
            ops.append(op)
            if a.mode == "active":
                ml *= op.mult_long
                ms *= op.mult_short
        self._write(day, ops, ml, ms)
        return ml, ms, ops

    def _write(self, day, ops, ml, ms):
        if not self.journal:
            return
        new = not os.path.exists(self.journal)
        with open(self.journal, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["logged_at", "day", "agent", "mode", "value", "note", "mult_long", "mult_short"])
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            modes = {a.name: a.mode for a in self.agents}
            for o in ops:
                w.writerow([now, str(day)[:10], o.agent, modes.get(o.agent), o.value, o.note, o.mult_long, o.mult_short])
            w.writerow([now, str(day)[:10], "COORDINATOR", "", "", "", ml, ms])


def gate_series(index: pd.DatetimeIndex, coord: Coordinator) -> pd.DataFrame:
    """Множники координатора для кожного дня (для бектесту)."""
    j, coord.journal = coord.journal, None
    rows = [coord.decide(t)[:2] for t in index]
    coord.journal = j
    return pd.DataFrame(rows, index=index, columns=["mult_long", "mult_short"])
