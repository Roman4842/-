"""Захисні агенти («охоронці»). Кожен дивиться на свою загрозу і може
  * entry(): зменшити/заборонити НОВИЙ вхід (множник 0..1);
  * stop():  підтягнути стоп відкритої позиції ближче (ніколи не відсуває).
Bot викликає всіх по черзі; множники перемножуються, стоп береться найближчий.

  VolatilityGuard  — вибух волатильності (ATR ≫ своєї медіани): не входити в хаос
  MarketGuard      — «погода» ринку: альти торгуємо лише в бік тренду біткоїна
  ShockGuard       — свічка-удар проти позиції (> k×ATR): стоп одразу ближче
  DrawdownGuard    — рахунок у просадці: розмір нових угод менше (як у професійних фондів)
  ThreatGuard      — загрози в новинах (злами, квантові комп'ютери, банкрутства, заборони):
                     без нових лонгів, стопи лонгів ближче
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
             "drawdown": DrawdownGuard, "threat": ThreatGuard}
    out = []
    for item in names.split(","):
        name, *args = item.strip().split(":")
        if name in table:
            out.append(table[name](*map(float, args)))
    return out


# ------------------------------------------------------------------ загрози в новинах
THREAT_WORDS = {   # слово/фраза в заголовку → вага
    "hack": 3, "hacked": 3, "exploit": 3, "drained": 3, "stolen": 3, "heist": 3,
    "quantum": 3, "break encryption": 4, "51% attack": 4,
    "halts withdrawals": 5, "suspends withdrawals": 5, "pauses withdrawals": 5,
    "insolvent": 5, "insolvency": 5, "bankrupt": 5, "bankruptcy": 5, "collapse": 3,
    "depeg": 4, "de-peg": 4, "loses peg": 4,
    "ban": 2, "bans": 2, "banned": 2, "crackdown": 2, "sues": 2, "lawsuit": 2, "charges": 2,
    "indictment": 2, "arrested": 2, "delist": 2, "emergency": 2, "outage": 2, "crash": 2, "plunge": 2,
}
MAJOR = ["bitcoin", "btc", "ethereum", "binance", "coinbase", "tether", "usdt", "bybit", "okx",
         "sec", "fed", "china", "usa", "u.s."]
RSS = ["https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss"]


def threat_score(titles: list[str]) -> tuple[float, list[str]]:
    """Сума ваг загрозливих слів; заголовок про великих гравців рахується вдвічі."""
    total, hits = 0.0, []
    for t in titles:
        low = f" {t.lower()} "
        w = sum(v for k, v in THREAT_WORDS.items() if f" {k}" in low)
        if w:
            if any(m in low for m in MAJOR):
                w *= 2
            total += w
            hits.append(t)
    return total, hits


def rss_titles(urls=RSS, session=None, hours: float = 24) -> list[str]:
    """Заголовки за останні `hours` годин із RSS криптомедіа (без ключів)."""
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime
    import requests
    s = session or requests.Session()
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for u in urls:
        try:
            root = ET.fromstring(s.get(u, timeout=15).content)
        except Exception:
            continue
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            try:
                ts = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate")))
            except Exception:
                ts = now
            if title and (now - ts) <= pd.Timedelta(hours=hours):
                out.append(title)
    return out


class ThreatGuard(Guard):
    """Агент загроз: читає свіжі заголовки; якщо загроза ≥ threshold —
    не відкриває нові ЛОНГИ і підтягує стопи лонгів до tight×ATR. Шорти не чіпає
    (історія: при Terra, Celsius, злам Bybit трендова система вже стояла в шорті)."""
    name = "threat"

    def __init__(self, threshold: float = 10, tight: float = 1.0, source=None):
        self.threshold, self.tight = float(threshold), float(tight)
        self.src = source or rss_titles
        self._day, self._score, self.hits = None, 0.0, []

    def _check(self):
        day = pd.Timestamp.now(tz="UTC").normalize()
        if self._day != day:
            try:
                titles = self.src()
                self._score, self.hits = threat_score(titles)
                if not titles:
                    import logging
                    logging.getLogger("bot").warning("Агент загроз: новини недоступні (мережа?) — торгую без нього")
            except Exception:
                self._score, self.hits = 0.0, []
            self._day = day
        return self._score >= self.threshold

    def entry(self, sym, d, side, bot):
        if side > 0 and self._check():
            bot._act("threat", score=self._score, headlines=self.hits[:5])
            return 0.0
        return 1.0

    def stop(self, sym, d, side, stop, bot):
        if side > 0 and self._check():
            return d.iloc[-1]["close"] - self.tight * d.iloc[-1]["atr"]
        return None
