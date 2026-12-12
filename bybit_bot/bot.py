"""Живий бот для ф'ючерсів Bybit (USDT-перпетуали).

Логіка ідентична бектесту (strategy.py). Раз на добу, після закриття
денної свічки (00:00 UTC), для кожної монети:
  * є позиція  -> вихід по каналу або підтягування стоп-лосу на біржі;
  * нема позиції -> перевірка пробою; вхід ринковим ордером одразу зі
    стоп-лосом на біржі (стоп працює навіть якщо бот вимкнеться).

Безпека за замовчуванням:
  * TESTNET (тестова біржа з фейковими грошима);
  * DRY_RUN — нічого не відправляє, лише пише в лог, що зробив би.
Реальна торгівля лише при  BYBIT_TESTNET=0  і  --live.

Запуск:
  export BYBIT_API_KEY=...  BYBIT_API_SECRET=...
  python bot.py              # dry-run, testnet, один прохід
  python bot.py --live       # реальні ордери на testnet
  python bot.py --live --loop  # працює постійно, діє раз на день
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import numpy as np
import pandas as pd
from datetime import datetime, timezone

from bybit_client import BybitClient, BybitError, round_step
from strategy import Params, add_indicators, entry_signal, exit_signal, position_qty, trail_stop

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# Параметри обрані walk-forward тестом (див. README_BOT.md)
PARAMS = Params(entry_len=30, exit_len=20, trend_len=50, atr_len=20,
                stop_atr=3.0, risk_per_trade=0.02, max_leverage=2.0, allow_short=True,
                trail_atr_cap=1.5)

log = logging.getLogger("bot")


# Не входити, якщо фандинг ПРОТИ нас більший за це значення за 8 год (0.05% = 5x норми).
MAX_ADVERSE_FUNDING = 0.0005
# Аварійна зупинка: при просадці від піку більше цього — нові угоди не відкриваються
# (наявні позиції й надалі ведуться стопами). Скидається видаленням файлу стану.
MAX_DRAWDOWN = 0.25


class EodhdNews:
    """Денний настрій новин про BTC з EODHD (/api/sentiments). Помилка мережі → None (фільтр не діє)."""

    def __init__(self, key: str = "demo"):
        self.key, self._cache = key, {}

    def __call__(self, day) -> float | None:
        day = pd.Timestamp(day).strftime("%Y-%m-%d")
        if day not in self._cache:
            import requests
            try:
                r = requests.get("https://eodhd.com/api/sentiments", timeout=10, params={
                    "s": "BTC-USD.CC", "from": day, "to": day, "api_token": self.key, "fmt": "json"}).json()
                rows = r.get("BTC-USD.CC", []) if isinstance(r, dict) else []
                self._cache[day] = float(rows[0]["normalized"]) if rows else None
            except Exception:
                return None
        return self._cache[day]


class Bot:
    def __init__(self, client: BybitClient, symbols=SYMBOLS, params: Params = PARAMS, dry_run: bool = True,
                 state_file: str | None = "bot_state.json", notifier=None,
                 allow_min_order: bool = True, use_limit: bool = True, coordinator=None,
                 mode: str = "breakout", always_lev: float = 2.0, always_fast: int = 3, always_slow: int = 10,
                 sizing: str = "risk", margin_pct: float = 0.10, max_heat: float = 0.0,
                 guards: list | None = None, tp_r: float = 0.0, tp_frac: float = 0.5,
                 vol_n: int = 96, vol_mult: float = 3.0, vol_stop_atr: float = 2.0, vol_hours: int = 120,
                 vol_be_r: float = 1.0, vol_min_body: float = 0.0, vol_min_brk: float = 0.0,
                 learn_months: int = 0, cons_thr: float = 0.7, cons_stop: float = 2.0, cons_trail: float = 3.0,
                 cons_bars: int = 30, zone_days: int = 0, zone_out_mult: float = 0.5,
                 news=None, news_against_mult: float = 0.5,
                 cb_streak: int = 0, cb_cool_h: float = 24.0, cb_week: float = 0.0, cb_month: float = 0.0,
                 sess_from: int = 0, sess_to: int = 24):
        self.c = client
        self.symbols = list(symbols)
        self.p = params
        self.dry = dry_run
        self.state_file = state_file
        self.allow_min_order = allow_min_order   # мінімальний ордер для малих рахунків
        self.use_limit = use_limit               # вхід лімітним (maker), потім ринковим
        self._equity = 0.0
        self._open_risk = 0.0
        self.sizing = sizing                  # "risk" (ризик до стопу) | "margin" (як повзунок Bybit)
        # «теплова» межа черепах: сумарний ризик усіх позицій до стопів ≤ max_heat × капітал (0 = вимк.)
        self.max_heat = max_heat
        self.guards = guards or []             # захисні агенти (guards.py)
        # часткова фіксація прибутку: tp_frac позиції лімітним reduce-only ордером на +tp_r × R
        self.tp_r, self.tp_frac = tp_r, tp_frac
        # режим "volume" (годинні свічки): пробій vol_n-годинного каналу при обсязі > vol_mult × середній,
        # за денним трендом; стоп vol_stop_atr × ATR(24 год), вихід через vol_hours годин (intraday.py)
        self.vol_n, self.vol_mult, self.vol_stop_atr, self.vol_hours = vol_n, vol_mult, vol_stop_atr, vol_hours
        # фільтр «імпульсу»: тіло свічки пробою ≥ vol_min_body×ATR, закриття за рівнем ≥ vol_min_brk×ATR
        self.vol_min_body, self.vol_min_brk = vol_min_body, vol_min_brk
        # самонавчання (learner.py): щомісяця підбирати vol_n/vol_mult/фільтр на останніх learn_months місяцях
        self.learn_months = learn_months
        # режим "consensus" (4h, indicators.py): поріг голосів, стоп/трейл у ATR, макс. тривалість у свічках
        # зона обсягу (research_zone_filter.py): пробій у «порожнечу» за межі zone_days-денного профілю
        # (попереду немає торгованого обсягу) → розмір × zone_out_mult (0 = пропустити); 0 днів = вимк.
        self.zone_days, self.zone_out_mult = zone_days, zone_out_mult
        # настрій новин (research_sentiment.py): news(день) → настрій BTC за цей день (EODHD) або None;
        # якщо вчорашні новини проти угоди (≤ 0) → розмір × news_against_mult; немає даних → без змін
        self.news, self.news_against_mult = news, news_against_mult
        # запобіжник просадки (скіл drawdown-circuit-breaker): cb_streak збиткових угод поспіль → пауза cb_cool_h год;
        # втрата cb_week (частка) від капіталу на початок тижня / cb_month — від початку місяця → без нових угод до
        # наступного тижня / місяця. 0 = вимк. Результат угоди — зміна капіталу від входу до закриття (наближено).
        self.cb_streak, self.cb_cool_h, self.cb_week, self.cb_month = cb_streak, cb_cool_h, cb_week, cb_month
        # сесія великих гравців (research_btc2.py): пробої лише зі свічок, що відкрились у [sess_from, sess_to) UTC
        self.sess_from, self.sess_to = sess_from, sess_to
        self.cons_thr, self.cons_stop, self.cons_trail, self.cons_bars = cons_thr, cons_stop, cons_trail, cons_bars
        self.vol_be_r = vol_be_r   # стоп у беззбиток, коли угода дала +vol_be_r R (research_exits_h.py)
        self.margin_pct = margin_pct          # частка доступного балансу як маржа угоди
        self.mode = mode                      # "breakout" (пробій) | "always" (завжди в ринку)
        self.always_lev, self.always_fast, self.always_slow = always_lev, always_fast, always_slow
        self.coord = coordinator              # агенти (страх/жадібність, новини); None = без них
        self._mult = (1.0, 1.0)
        self.notify = notifier or (lambda text: None)
        self.state = self._load_state()
        # після ордера на справжній біржі перевіряємо, що позиція/стоп дійсно є
        self.verify = isinstance(client, BybitClient)
        self.actions: list[dict] = []  # журнал рішень (для тестів і логів)

    # ------------------------------------------------------------- стан
    def _load_state(self) -> dict:
        if self.state_file and os.path.exists(self.state_file):
            with open(self.state_file) as f:
                return json.load(f)
        return {"last_bar": {}, "peak_equity": 0.0, "halted": False}

    def _save_state(self):
        if self.state_file and not self.dry:
            tmp = self.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.state, f, indent=2)
            os.replace(tmp, self.state_file)

    def _act(self, kind: str, **kw):
        rec = {"action": kind, **kw}
        self.actions.append(rec)
        log.info("%s%s", "[DRY] " if self.dry else "", json.dumps(rec, default=str))
        if kind in ("enter", "exit", "halt", "error", "agents", "learn"):
            self.notify(("[DRY] " if self.dry else "") + json.dumps(rec, default=str, ensure_ascii=False))
        return rec

    def _verify(self, sym: str, expect_side: int, stop: float | None = None, tries: int = 5):
        """Переконатися, що ордер виконано; якщо стоп не прикріпився — поставити його."""
        if not self.verify:
            return
        for _ in range(tries):
            time.sleep(1.0)
            pos = self.c.position(sym)
            if pos["side"] == expect_side:
                if expect_side != 0 and pos["stop"] is None and stop:
                    self.c.set_stop(sym, stop)
                    self._act("stop_reattached", symbol=sym, stop=stop)
                return
        self._act("error", symbol=sym, error=f"позиція не відповідає очікуваній (side={expect_side})")

    def _cancel_tp(self, sym: str):
        oid = self.state.get("tp", {}).pop(sym, None)
        if oid and hasattr(self.c, "cancel_order"):
            try:
                self.c.cancel_order(sym, oid)
            except BybitError as e:
                log.warning("%s: не вдалося скасувати тейк %s: %s", sym, oid, e)

    def step(self) -> list[dict]:
        """Один прохід по всіх монетах. Викликати після закриття денної свічки."""
        self.actions = []
        equity = self.c.equity_usdt()
        self._equity = equity
        st = self.state
        st["peak_equity"] = max(st.get("peak_equity", 0.0), equity)
        dd = 1 - equity / st["peak_equity"] if st["peak_equity"] > 0 else 0.0
        if dd >= MAX_DRAWDOWN and not st.get("halted"):
            st["halted"] = True
            self._act("halt", equity=equity, peak=st["peak_equity"], drawdown=round(dd, 3))
        self._cb_update(equity)
        self._mult = (1.0, 1.0)
        if self.coord is not None:
            ml, ms, ops = self.coord.decide(pd.Timestamp.now(tz="UTC").normalize())
            self._mult = (ml, ms)
            self._act("agents", mult_long=ml, mult_short=ms,
                      opinions={o.agent: {"value": o.value, "note": o.note} for o in ops})
        # сумарний ризик відкритих позицій (до їхніх стопів) — для ліміту на мінімальні ордери
        self._open_risk = 0.0
        if self.allow_min_order or self.max_heat:
            for s in self.symbols:
                try:
                    ps = self.c.position(s)
                except BybitError:
                    continue
                if ps["side"] and ps["stop"]:
                    px = ps["entry"]
                    self._open_risk += ps["size"] * max(0.0, ps["side"] * (px - ps["stop"]))
        if self.mode == "volume" and self.learn_months:
            self._learn()
        per_symbol = equity / len(self.symbols)
        log.info("Капітал %.2f USDT, на монету %.2f, просадка %.1f%%", equity, per_symbol, dd * 100)
        for sym in self.symbols:
            try:
                self._handle(sym, per_symbol)
            except BybitError as e:
                log.error("%s: %s", sym, e)
                self._act("error", symbol=sym, error=str(e))
        self._save_state()
        return self.actions

    def _learn(self):
        """Раз на календарний місяць: перебрати налаштування на минулих даних і взяти найкращі."""
        import learner
        now = self.c.klines(self.symbols[0], "60", limit=2).index[-1]
        month = now.strftime("%Y-%m")
        lp = self.state.get("learned")
        if lp and lp.get("month") == month:
            self.vol_n, self.vol_mult, self.vol_min_body, self.vol_min_brk = int(lp["params"][0]), *lp["params"][1:]
            return
        hours = (self.learn_months + 3) * 31 * 24
        try:
            frames = {s: learner.history(self.c, s, hours) for s in self.symbols}
        except BybitError as e:
            return self._act("learn_error", error=str(e))
        best = learner.choose(frames, self.learn_months, be_r=self.vol_be_r, stop_atr=self.vol_stop_atr,
                              max_bars=self.vol_hours)
        if best is None:
            self._act("learn_skip", month=month)
            params = [self.vol_n, self.vol_mult, self.vol_min_body, self.vol_min_brk]
        else:
            params = list(best[0])
            self._act("learn", month=month, vol_n=params[0], vol_mult=params[1], min_body=params[2],
                      min_brk=params[3], past_R=round(best[1], 1), past_trades=best[2])
        self.vol_n, self.vol_mult, self.vol_min_body, self.vol_min_brk = int(params[0]), *params[1:]
        self.state["learned"] = {"month": month, "params": params}

    def _handle_always(self, sym: str, capital: float, df: pd.DataFrame):
        """Режим «завжди в ринку»: поки EMA(fast) > EMA(slow) — тримаємо лонг на always_lev
        від частки капіталу, інакше — без позиції (шорти в тестах погіршували результат).
        Аварійний стоп на біржі — на півдорозі до ліквідації."""
        c = df["close"]
        fast = c.ewm(span=self.always_fast).mean().iloc[-1]
        slow = c.ewm(span=self.always_slow).mean().iloc[-1]
        want = 1 if fast > slow else 0
        inst = self.c.instrument(sym)
        pos = self.c.position(sym)
        price = float(c.iloc[-1])
        if pos["side"] == 1 and want == 1:
            return self._act("hold", symbol=sym, side=1, mode="always")
        if pos["side"] != 0 and (want == 0 or pos["side"] != want):
            if not self.dry:
                self.c.market_order(sym, -pos["side"], pos["size"], reduce_only=True)
                self._verify(sym, expect_side=0)
            return self._act("exit", symbol=sym, side=pos["side"], qty=pos["size"], price=price, mode="always")
        if want == 0:
            return self._act("flat", symbol=sym, close=price, mode="always")
        if self.state.get("halted"):
            return self._act("skip_halted", symbol=sym, side=1)
        lev = self.always_lev
        qty = round_step(capital * lev / price, inst["qty_step"])
        if qty < inst["min_qty"] or qty * price < inst.get("min_notional", 5.0):
            return self._act("skip_small", symbol=sym, qty=qty, min_qty=inst["min_qty"])
        stop = round_step(price * (1 - 0.5 / lev), inst["tick"])  # півдороги до ліквідації
        if not self.dry:
            self.c.set_leverage(sym, max(lev, 1))
            if self.use_limit and hasattr(self.c, "limit_then_market"):
                self.c.limit_then_market(sym, 1, qty, stop_loss=stop, qty_step=inst["qty_step"])
            else:
                self.c.market_order(sym, 1, qty, stop_loss=stop)
            self._verify(sym, expect_side=1, stop=stop)
        return self._act("enter", symbol=sym, side=1, qty=qty, price=price, stop=stop, mode="always")

    def _handle_volume(self, sym: str, capital: float):
        from intraday import atr as h_atr
        df = self.c.klines(sym, "60", limit=300)
        if len(df) < self.vol_n + 30:
            return self._act("no_data", symbol=sym, bars=len(df))
        bar = df.index[-1]
        if self.state["last_bar"].get(sym) == str(bar):
            return self._act("already_done", symbol=sym, bar=str(bar))
        self.state["last_bar"][sym] = str(bar)
        inst = self.c.instrument(sym)
        pos = self.c.position(sym)
        price = float(df["close"].iloc[-1])
        times = self.state.setdefault("entry_bar", {})
        if pos["side"] != 0:
            t0 = pd.Timestamp(times.get(sym, str(bar)))
            age = int((bar - t0) / pd.Timedelta(hours=1)) + 1
            if age >= self.vol_hours:
                if not self.dry:
                    self.c.market_order(sym, -pos["side"], pos["size"], reduce_only=True)
                    self._verify(sym, expect_side=0)
                times.pop(sym, None)
                return self._act("exit", symbol=sym, side=pos["side"], qty=pos["size"], price=price,
                                 reason="time", mode="volume")
            dist = self.state.setdefault("vol_dist", {}).get(sym)
            sd = pos["side"]
            if (self.vol_be_r and dist and sd * (price - pos["entry"]) >= self.vol_be_r * dist
                    and (pos["stop"] is None or sd * (pos["entry"] - pos["stop"]) > 0)):
                be = round_step(pos["entry"], inst["tick"])
                if not self.dry:
                    self.c.set_stop(sym, be)
                return self._act("breakeven", symbol=sym, side=sd, stop=be, mode="volume")
            return self._act("hold", symbol=sym, side=pos["side"], hours=age, mode="volume")
        times.pop(sym, None)
        self.state.setdefault("vol_dist", {}).pop(sym, None)
        win = df.iloc[-self.vol_n - 1:-1]
        if df["volume"].iloc[-1] <= self.vol_mult * win["volume"].mean():
            return self._act("flat", symbol=sym, close=price, mode="volume")
        dd = self.c.klines(sym, "D", limit=150)
        dc = dd["close"]
        trend = 1 if dc.iloc[-1] > dc.ewm(span=50, adjust=False).mean().iloc[-1] else -1
        h_a = float(h_atr(df).iloc[-1])
        brk = self.vol_min_brk * h_a
        sig = 1 if price > win["high"].max() + brk and trend > 0 else -1 if price < win["low"].min() - brk and trend < 0 else 0
        if sig == 0:
            return self._act("flat", symbol=sym, close=price, mode="volume")
        if abs(price - float(df["open"].iloc[-1])) < self.vol_min_body * h_a:
            return self._act("skip_weak", symbol=sym, side=sig, mode="volume")
        if self.state.get("halted"):
            return self._act("skip_halted", symbol=sym, side=sig)
        if not (self.sess_from <= bar.hour < self.sess_to):
            return self._act("skip_session", symbol=sym, side=sig, hour=bar.hour, mode="volume")
        why = self._cb_block()
        if why:
            return self._act("skip_cb", symbol=sym, side=sig, rule=why)
        if sig * self.c.funding_rate(sym) > MAX_ADVERSE_FUNDING:
            return self._act("skip_funding", symbol=sym, side=sig)
        mult = self._mult[0] if sig > 0 else self._mult[1]
        if mult <= 0:
            return self._act("skip_agents", symbol=sym, side=sig)
        if self.zone_days:
            ahead = self._volume_ahead(sym, sig, price, h_a)
            if ahead == 0.0:
                if self.zone_out_mult <= 0:
                    return self._act("skip_zone", symbol=sym, side=sig, mode="volume")
                mult *= self.zone_out_mult
                self._act("zone_empty", symbol=sym, side=sig, mult=self.zone_out_mult)
        if self.news is not None:
            snt = self.news(bar.normalize() - pd.Timedelta(days=1))
            if snt is not None and sig * snt <= 0:
                if self.news_against_mult <= 0:
                    return self._act("skip_news", symbol=sym, side=sig, sentiment=snt, mode="volume")
                mult *= self.news_against_mult
                self._act("news_against", symbol=sym, side=sig, sentiment=snt, mult=self.news_against_mult)
        stop_dist = self.vol_stop_atr * h_a
        qty = round_step(min(capital * self.p.risk_per_trade / stop_dist, capital * self.p.max_leverage / price) * mult,
                         inst["qty_step"])
        if self.max_heat > 0 and self._open_risk + qty * stop_dist > self.max_heat * self._equity:
            qty = round_step(max(self.max_heat * self._equity - self._open_risk, 0) / stop_dist, inst["qty_step"])
        step = float(inst["qty_step"])
        min_q = max(inst["min_qty"], round_step(inst.get("min_notional", 5.0) / price + step * 0.999999, inst["qty_step"]))
        note = None
        if qty < min_q:
            budget = self.p.risk_per_trade * self._equity   # як у денному режимі: мінімальний ордер для малого рахунку
            if (self.allow_min_order and self._open_risk + min_q * stop_dist <= budget
                    and min_q * price <= self._equity * self.p.max_leverage):
                qty, note = min_q, "min_order"
            else:
                return self._act("skip_small", symbol=sym, qty=qty, min_qty=min_q)
        self._open_risk += qty * stop_dist
        stop = round_step(price - sig * stop_dist, inst["tick"])
        if not self.dry:
            self.c.set_leverage(sym, self.p.max_leverage)
            if self.use_limit and hasattr(self.c, "limit_then_market"):
                self.c.limit_then_market(sym, sig, qty, stop_loss=stop, qty_step=inst["qty_step"])
            else:
                self.c.market_order(sym, sig, qty, stop_loss=stop)
            self._verify(sym, expect_side=sig, stop=stop)
        times[sym] = str(bar + pd.Timedelta(hours=1))
        self.state.setdefault("vol_dist", {})[sym] = stop_dist
        if "cb" in self.state:
            self.state["cb"]["open"][sym] = self._equity
        return self._act("enter", symbol=sym, side=sig, qty=qty, price=price, stop=stop, mode="volume",
                         **({"note": note} if note else {}))

    def _now(self) -> pd.Timestamp:
        t = getattr(self.c, "t", None)
        return pd.Timestamp(t) if t is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)

    def _cb_update(self, equity: float):
        if not (self.cb_streak or self.cb_week or self.cb_month):
            return
        cb = self.state.setdefault("cb", {"open": {}, "streak": 0})
        now = self._now()
        wk, mo = str(now.to_period("W")), str(now.to_period("M"))
        if cb.get("wk") != wk:
            cb["wk"], cb["wk_eq"] = wk, equity
        if cb.get("mo") != mo:
            cb["mo"], cb["mo_eq"] = mo, equity
        for sym in list(cb["open"]):
            if self.c.position(sym)["side"] == 0:
                win = equity >= cb["open"].pop(sym)
                cb["streak"] = 0 if win else cb["streak"] + 1
                if self.cb_streak and cb["streak"] >= self.cb_streak:
                    cb["cool_until"] = str(now + pd.Timedelta(hours=self.cb_cool_h))
                    cb["streak"] = 0
                    self._act("cb_cooldown", until=cb["cool_until"])

    def _cb_block(self) -> str | None:
        cb = self.state.get("cb")
        if not cb:
            return None
        now = self._now()
        if cb.get("cool_until") and now < pd.Timestamp(cb["cool_until"]):
            return "cooldown"
        if self.cb_week and self._equity < cb.get("wk_eq", 0) * (1 - self.cb_week):
            return "week"
        if self.cb_month and self._equity < cb.get("mo_eq", 0) * (1 - self.cb_month):
            return "month"
        return None

    def _volume_ahead(self, sym, side, price, a, bins=48):
        """Частка обсягу профілю за zone_days днів у смузі [ціна, ціна ± 4 ATR] у бік угоди (0 = «порожнеча»)."""
        n = self.zone_days * 24
        d = self.c.klines(sym, "60", limit=n + 1).iloc[:-1]      # без свічки пробою
        if len(d) < n // 2:
            return None
        lo, hi = float(d["low"].min()), float(d["high"].max())
        if hi <= lo:
            return None
        idx = np.clip(((d["close"].to_numpy() - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
        vol = np.bincount(idx, weights=d["volume"].to_numpy(), minlength=bins)
        mid = lo + (np.arange(bins) + 0.5) * (hi - lo) / bins
        a0, a1 = sorted((price, price + side * 4 * a))
        return float(vol[(mid >= a0) & (mid <= a1)].sum() / vol.sum())

    def _handle_consensus(self, sym: str, capital: float):
        """Режим "consensus" (4h): 24 індикатори голосують (indicators.py); вхід при перетині ±cons_thr,
        стоп cons_stop×ATR, трейлінг cons_trail×ATR від закриття, вихід через cons_bars свічок."""
        import indicators
        from intraday import atr as h_atr
        df = self.c.klines(sym, "240", limit=400)
        if len(df) < 260:
            return self._act("no_data", symbol=sym, bars=len(df))
        bar = df.index[-1]
        if self.state["last_bar"].get(sym) == str(bar):
            return self._act("already_done", symbol=sym, bar=str(bar))
        self.state["last_bar"][sym] = str(bar)
        inst = self.c.instrument(sym)
        pos = self.c.position(sym)
        price = float(df["close"].iloc[-1])
        a = float(h_atr(df).iloc[-1])
        times = self.state.setdefault("entry_bar", {})
        if pos["side"] != 0:
            sd = pos["side"]
            age = int((bar - pd.Timestamp(times.get(sym, str(bar)))) / pd.Timedelta(hours=4)) + 1
            if age >= self.cons_bars:
                if not self.dry:
                    self.c.market_order(sym, -sd, pos["size"], reduce_only=True)
                    self._verify(sym, expect_side=0)
                times.pop(sym, None)
                return self._act("exit", symbol=sym, side=sd, qty=pos["size"], price=price, reason="time", mode="consensus")
            new = round_step(price - sd * self.cons_trail * a, inst["tick"])
            if pos["stop"] is None or sd * (new - pos["stop"]) > 0:
                if not self.dry:
                    self.c.set_stop(sym, new)
                return self._act("trail_stop", symbol=sym, side=sd, old=pos["stop"], new=new, mode="consensus")
            return self._act("hold", symbol=sym, side=sd, bars=age, mode="consensus")
        times.pop(sym, None)
        sc = indicators.votes(df).mean(axis=1)
        s1, s0 = float(sc.iloc[-1]), float(sc.iloc[-2])
        thr = self.cons_thr
        sig = 1 if s1 > thr and not s0 > thr else -1 if s1 < -thr and not s0 < -thr else 0
        if sig == 0:
            return self._act("flat", symbol=sym, score=round(s1, 2), mode="consensus")
        if self.state.get("halted"):
            return self._act("skip_halted", symbol=sym, side=sig)
        if sig * self.c.funding_rate(sym) > MAX_ADVERSE_FUNDING:
            return self._act("skip_funding", symbol=sym, side=sig)
        mult = self._mult[0] if sig > 0 else self._mult[1]
        if mult <= 0:
            return self._act("skip_agents", symbol=sym, side=sig)
        return self._enter_risk(sym, sig, price, self.cons_stop * a, capital, mult, inst, bar + pd.Timedelta(hours=4),
                                "consensus", score=round(s1, 2))

    def _enter_risk(self, sym, sig, price, stop_dist, capital, mult, inst, t_entry, mode, **extra):
        qty = round_step(min(capital * self.p.risk_per_trade / stop_dist, capital * self.p.max_leverage / price) * mult,
                         inst["qty_step"])
        if self.max_heat > 0 and self._open_risk + qty * stop_dist > self.max_heat * self._equity:
            qty = round_step(max(self.max_heat * self._equity - self._open_risk, 0) / stop_dist, inst["qty_step"])
        step = float(inst["qty_step"])
        min_q = max(inst["min_qty"], round_step(inst.get("min_notional", 5.0) / price + step * 0.999999, inst["qty_step"]))
        note = None
        if qty < min_q:
            budget = self.p.risk_per_trade * self._equity
            if (self.allow_min_order and self._open_risk + min_q * stop_dist <= budget
                    and min_q * price <= self._equity * self.p.max_leverage):
                qty, note = min_q, "min_order"
            else:
                return self._act("skip_small", symbol=sym, qty=qty, min_qty=min_q)
        self._open_risk += qty * stop_dist
        stop = round_step(price - sig * stop_dist, inst["tick"])
        if not self.dry:
            self.c.set_leverage(sym, self.p.max_leverage)
            if self.use_limit and hasattr(self.c, "limit_then_market"):
                self.c.limit_then_market(sym, sig, qty, stop_loss=stop, qty_step=inst["qty_step"])
            else:
                self.c.market_order(sym, sig, qty, stop_loss=stop)
            self._verify(sym, expect_side=sig, stop=stop)
        self.state.setdefault("entry_bar", {})[sym] = str(t_entry)
        return self._act("enter", symbol=sym, side=sig, qty=qty, price=price, stop=stop, mode=mode,
                         **extra, **({"note": note} if note else {}))

    def _handle(self, sym: str, capital: float):
        if self.mode == "volume":
            return self._handle_volume(sym, capital)
        if self.mode == "consensus":
            return self._handle_consensus(sym, capital)
        df = self.c.klines(sym, "D", limit=max(300, self.p.trend_len * 3))
        need = (self.always_slow if self.mode == "always" else max(self.p.trend_len, self.p.entry_len, self.p.atr_len)) + 2
        if len(df) < need:
            return self._act("no_data", symbol=sym, bars=len(df))  # монета щойно з'явилась
        bar = str(df.index[-1])
        if self.state["last_bar"].get(sym) == bar:
            return self._act("already_done", symbol=sym, bar=bar)
        self.state["last_bar"][sym] = bar
        if self.mode == "always":
            return self._handle_always(sym, capital, df)
        d = add_indicators(df, self.p)
        row = d.iloc[-1]
        inst = self.c.instrument(sym)
        pos = self.c.position(sym)

        if pos["side"] != 0:
            side = pos["side"]
            if exit_signal(row, side):
                if not self.dry:
                    self._cancel_tp(sym)
                    self.c.market_order(sym, -side, pos["size"], reduce_only=True)
                    self._verify(sym, expect_side=0)
                return self._act("exit", symbol=sym, side=side, qty=pos["size"], price=row["close"])
            cur = pos["stop"] if pos["stop"] else row["close"] - side * self.p.stop_atr * row["atr"]
            target = trail_stop(side, cur, row, self.p)
            for g in self.guards:
                gs = g.stop(sym, d, side, target, self)
                if gs is not None and side * (gs - target) > 0 and side * (row["close"] - gs) > 0:
                    target = gs
                    self._act("guard_stop", symbol=sym, guard=g.name, stop=round(gs, 6))
            new_stop = round_step(target, inst["tick"])
            better = (side > 0 and new_stop > cur) or (side < 0 and new_stop < cur) or pos["stop"] is None
            if better:
                if not self.dry:
                    self.c.set_stop(sym, new_stop)
                return self._act("trail_stop", symbol=sym, side=side, old=pos["stop"], new=new_stop)
            return self._act("hold", symbol=sym, side=side, stop=cur)

        if not self.dry:
            self._cancel_tp(sym)       # позиція закрилась стопом — прибрати старий тейк
        sig = entry_signal(row, self.p)
        if sig == 0:
            return self._act("flat", symbol=sym, close=row["close"])
        if self.state.get("halted"):
            return self._act("skip_halted", symbol=sym, side=sig)
        funding = self.c.funding_rate(sym)
        if sig * funding > MAX_ADVERSE_FUNDING:  # лонг платить при +, шорт при -
            return self._act("skip_funding", symbol=sym, side=sig, funding=funding)
        mult = self._mult[0] if sig > 0 else self._mult[1]
        if mult <= 0:
            return self._act("skip_agents", symbol=sym, side=sig)
        for g in self.guards:
            m = g.entry(sym, d, sig, self)
            if m <= 0:
                return self._act("skip_guard", symbol=sym, side=sig, guard=g.name)
            mult *= m
        price = row["close"]
        stop_dist = self.p.stop_atr * row["atr"]
        qty = round_step(position_qty(capital, price, row["atr"], self.p) * mult, inst["qty_step"])
        if self.sizing == "margin":
            # як повзунок у застосунку Bybit: margin_pct% доступного балансу × плече
            avail = self.c.available_usdt() if hasattr(self.c, "available_usdt") else self._equity
            notional = avail * self.margin_pct * self.p.max_leverage * mult
            qty = round_step(notional / price, inst["qty_step"])
            # крос-маржа: приблизна відстань до ліквідації = вільний баланс / номінал.
            # Якщо стоп стратегії далі — ставимо стоп на 80% шляху до ліквідації,
            # щоб закритись стопом, а не ліквідацією (з її комісією).
            if qty > 0:
                liq_dist = price * (avail / (qty * price) - 0.005)
                if stop_dist > 0.8 * liq_dist:
                    stop_dist = max(0.8 * liq_dist, price * 0.002)
        min_notional = inst.get("min_notional", 5.0)
        # найменший ордер, який прийме біржа
        step = float(inst["qty_step"])
        min_q = max(inst["min_qty"], round_step(min_notional / price + step * 0.999999, inst["qty_step"]))
        note = None
        if qty < min_q:
            eq = self._equity
            # Малий рахунок: дозволяємо мінімальний ордер, якщо його ризик (до стопу) не більший
            # за risk_per_trade від УСЬОГО депозиту, а номінал вміщується в плече.
            # ...і сумарний ризик усіх відкритих позицій разом з нею не перевищує той самий бюджет.
            budget = self.p.risk_per_trade * eq
            if (self.allow_min_order and min_q * stop_dist <= budget
                    and self._open_risk + min_q * stop_dist <= budget
                    and min_q * price <= eq * self.p.max_leverage):
                qty, note = min_q, "min_order"
                self._open_risk += min_q * stop_dist
            else:
                return self._act("skip_small", symbol=sym, qty=qty, min_qty=min_q,
                                 notional=round(qty * price, 2))
        if self.max_heat > 0 and note is None:
            room = self.max_heat * self._equity - self._open_risk
            if qty * stop_dist > room:
                qty = round_step(max(room, 0.0) / stop_dist, inst["qty_step"])
                if qty < min_q:
                    return self._act("skip_heat", symbol=sym, side=sig, open_risk=round(self._open_risk, 2))
                note = "heat_cap"
            self._open_risk += qty * stop_dist
        stop = round_step(price - sig * stop_dist, inst["tick"])
        if not self.dry:
            self.c.set_leverage(sym, self.p.max_leverage)
            if self.use_limit and hasattr(self.c, "limit_then_market"):
                self.c.limit_then_market(sym, sig, qty, stop_loss=stop, qty_step=inst["qty_step"])
            else:
                self.c.market_order(sym, sig, qty, stop_loss=stop)
            self._verify(sym, expect_side=sig, stop=stop)
        rec = dict(symbol=sym, side=sig, qty=qty, price=price, stop=stop)
        if self.tp_r > 0 and self.mode != "always":
            tq = round_step(qty * self.tp_frac, inst["qty_step"])
            if tq >= inst["min_qty"] and tq * price >= inst.get("min_notional", 5.0):
                tp_px = round_step(price + sig * self.tp_r * stop_dist, inst["tick"])
                rec["take_profit"] = tp_px
                if not self.dry and hasattr(self.c, "take_profit"):
                    self.state.setdefault("tp", {})[sym] = self.c.take_profit(sym, sig, tq, tp_px)
        if note:
            rec["note"] = note
        return self._act("enter", **rec)


def preflight(client: BybitClient, symbols=SYMBOLS) -> bool:
    """Перевірка перед стартом. Повертає True, якщо все гаразд."""
    ok = True

    def line(good: bool, text: str):
        nonlocal ok
        ok = ok and bool(good)
        print(("✅ " if good else "❌ ") + text)
    try:
        for s in symbols:
            df = client.klines(s, "D", limit=10)
            line(len(df) > 0, f"{s}: свічки отримано, остання закрита {df.index[-1].date()}")
        eq = client.equity_usdt()
        line(eq > 0, f"Капітал: {eq:.2f} USDT")
        for s in symbols:
            line(client.position_mode_ok(s), f"{s}: one-way режим позицій")
            inst = client.instrument(s)
            df = client.klines(s, "D", limit=PARAMS.trend_len * 3)
            from strategy import add_indicators as ai
            row = ai(df, PARAMS).iloc[-1]
            q = position_qty(eq / len(symbols), row["close"], row["atr"], PARAMS)
            line(q >= inst["min_qty"], f"{s}: розмір угоди {q:.6f} ≥ мінімум {inst['min_qty']}"
                 + ("" if q >= inst["min_qty"] else " — замалий капітал для цієї монети"))
    except BybitError as e:
        line(False, f"Помилка API: {e}")
    print("Готово до роботи" if ok else "Є проблеми — виправте перед запуском")
    return ok


def build_coordinator():
    """Агенти. Режим кожного: active (впливає на угоди) | observe (лише журнал) | off.
    За замовчуванням обидва ЛИШЕ спостерігають: у бектесті 2018–26 фільтр страху/жадібності
    погіршив результат (research_agents.py), а історії новин для перевірки ще немає.
      BOT_AGENT_FNG=observe        BOT_AGENT_FNG_RULE=contrarian|follow|half
      BOT_AGENT_NEWS=observe"""
    from agents import Coordinator, FearGreedAgent, NewsAgent, fng_live, gdelt_tone_live
    agents = []
    m = os.environ.get("BOT_AGENT_FNG", "observe")
    if m != "off":
        agents.append(FearGreedAgent(fng_live(), rule=os.environ.get("BOT_AGENT_FNG_RULE", "contrarian"), mode=m))
    m = os.environ.get("BOT_AGENT_NEWS", "observe")
    if m != "off":
        agents.append(NewsAgent(gdelt_tone_live(), mode=m))
    if any(a.mode == "active" for a in agents):
        log.warning("Увімкнено активних агентів: %s — вони не пройшли бектест",
                    [a.name for a in agents if a.mode == "active"])
    return Coordinator(agents) if agents else None


def telegram_notifier():
    """Сповіщення в Telegram, якщо задані TELEGRAM_TOKEN і TELEGRAM_CHAT_ID."""
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return None
    import requests

    def send(text: str):
        try:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": text[:4000]}, timeout=10)
        except Exception as e:  # сповіщення не повинні ламати торгівлю
            log.warning("Telegram: %s", e)
    return send


def seconds_to_next_run(now: datetime | None = None, delay_min: int = 2) -> float:
    now = now or datetime.now(timezone.utc)
    nxt = now.replace(hour=0, minute=delay_min, second=0, microsecond=0)
    if nxt <= now:
        nxt = nxt.fromtimestamp(nxt.timestamp() + 86400, timezone.utc)
    return (nxt - now).total_seconds()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="реально відправляти ордери")
    ap.add_argument("--loop", action="store_true", help="працювати постійно (раз на добу о 00:02 UTC)")
    ap.add_argument("--check", action="store_true", help="перевірити ключі, баланс і режим позицій")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("bot.log")])
    testnet = os.environ.get("BYBIT_TESTNET", "1") != "0"
    client = BybitClient(os.environ.get("BYBIT_API_KEY", ""), os.environ.get("BYBIT_API_SECRET", ""),
                         testnet=testnet)
    if args.check:
        raise SystemExit(0 if preflight(client) else 1)
    global MAX_DRAWDOWN
    params = PARAMS
    # Налаштування ризику без зміни коду (див. risk_sweep.py для діапазонів):
    #   BOT_RISK=5          ризик на угоду, % (за замовчуванням 2)
    #   BOT_MAX_LEVERAGE=2  стеля плеча
    #   BOT_MAX_DRAWDOWN=25 аварійна зупинка нових угод при такій просадці, %
    # Готові профілі (див. max_sweep.py — дані 2018–2026 з реальною ліквідацією):
    #   min        1%  ризику, плече 2x   ~+5%/рік,  просадки до ~-5%
    #   safe       2%  (за замовчуванням) ~+8%/рік,  до ~-9%
    #   moderate   5%  плече 5x           ~+20%/рік, до ~-20%
    #   aggressive 10% плече 10x          ~+40%/рік, до ~-36%
    #   max        20% плече 10x          найбільше зростання на 2023–26; просадки до ~-60%
    # Ризик понад 20% на свіжих даних дає МЕНШЕ грошей (50% — збиток), тож профілю вище немає.
    PROFILES = {"min": (1, 2, 10), "safe": (2, 2, 25), "moderate": (5, 5, 35),
                "aggressive": (10, 10, 50), "max": (20, 10, 75)}
    prof = os.environ.get("BOT_PROFILE", "").lower()
    if prof:
        if prof not in PROFILES:
            raise SystemExit(f"Невідомий BOT_PROFILE={prof}. Варіанти: {', '.join(PROFILES)}")
        r_, l_, dd_ = PROFILES[prof]
        params = Params(**{**params.to_dict(), "risk_per_trade": r_ / 100, "max_leverage": l_})
        MAX_DRAWDOWN = dd_ / 100
        log.info("Профіль %s", prof)
    if os.environ.get("BOT_RISK"):
        params = Params(**{**params.to_dict(), "risk_per_trade": float(os.environ["BOT_RISK"]) / 100})
    if os.environ.get("BOT_MAX_LEVERAGE"):
        params = Params(**{**params.to_dict(), "max_leverage": float(os.environ["BOT_MAX_LEVERAGE"])})
    if os.environ.get("BOT_MAX_DRAWDOWN"):
        MAX_DRAWDOWN = float(os.environ["BOT_MAX_DRAWDOWN"]) / 100
    if params.risk_per_trade > 0.20:
        log.warning("!!! Ризик понад 20%%: у тестах 2023–26 це давало МЕНШЕ прибутку, ніж 20%%, а 50%% — збиток")
    if params.risk_per_trade > 0.10:
        log.warning("!!! Ризик %.0f%% на угоду: висока ймовірність втратити більшу частину рахунку", params.risk_per_trade * 100)
    log.info("Ризик на угоду %.1f%%, стеля плеча %gx, аварійна зупинка при просадці %.0f%%",
             params.risk_per_trade * 100, params.max_leverage, MAX_DRAWDOWN * 100)
    symbols = [s.strip().upper() for s in os.environ.get("BOT_SYMBOLS", ",".join(SYMBOLS)).split(",") if s.strip()]
    log.info("Монети: %s", ", ".join(symbols))
    bot = Bot(client, symbols=symbols, params=params, dry_run=not args.live, notifier=telegram_notifier(),
              coordinator=build_coordinator(), mode=os.environ.get("BOT_MODE", "breakout"),
              sizing="margin" if os.environ.get("BOT_MARGIN_PCT") else "risk",
              margin_pct=float(os.environ.get("BOT_MARGIN_PCT", "10")) / 100,
              # у режимі повзунка ліміт 20% обов'язковий за замовчуванням: без нього 11 монет × 25x = ліквідація
              max_heat=float(os.environ.get("BOT_MAX_HEAT", "20" if os.environ.get("BOT_MARGIN_PCT") else "0")) / 100,
              always_lev=float(os.environ.get("BOT_ALWAYS_LEVERAGE", "2")),
              guards=__import__("guards").build_guards(os.environ.get("BOT_GUARDS", "")),
              tp_r=float(os.environ.get("BOT_TAKE_PROFIT_R", "0")),
              tp_frac=float(os.environ.get("BOT_TAKE_PROFIT_PART", "50")) / 100,
              vol_mult=float(os.environ.get("BOT_VOLUME_MULT", "3")),
              vol_be_r=float(os.environ.get("BOT_BREAKEVEN_R", "1")),
              vol_min_body=float(os.environ.get("BOT_MIN_BODY_ATR", "2.05")),   # фільтр імпульсу (diagnose_volume.py)
              vol_min_brk=float(os.environ.get("BOT_MIN_BREAK_ATR", "1.02")),
              learn_months=int(os.environ.get("BOT_SELF_LEARN_MONTHS", "6")),
              zone_days=int(os.environ.get("BOT_ZONE_DAYS", "30")),            # research_zone_filter.py
              zone_out_mult=float(os.environ.get("BOT_ZONE_OUT_MULT", "0.5")),
              news=EodhdNews(os.environ.get("BOT_EODHD_KEY", "demo")) if os.environ.get("BOT_NEWS", "0") == "1" else None,
              news_against_mult=float(os.environ.get("BOT_NEWS_AGAINST_MULT", "0.5")),
              cb_streak=int(os.environ.get("BOT_CB_STREAK", "2")),                 # зп: правила скілу drawdown-circuit-breaker
              cb_cool_h=float(os.environ.get("BOT_CB_COOL_H", "24")),
              cb_week=float(os.environ.get("BOT_CB_WEEK_PCT", "5")) / 100,
              cb_month=float(os.environ.get("BOT_CB_MONTH_PCT", "8")) / 100,
              sess_from=int(os.environ.get("BOT_SESSION_FROM", "0")), sess_to=int(os.environ.get("BOT_SESSION_TO", "24")))
    if bot.guards:
        log.info("Охоронці: %s (у тестах на правилах Bybit жоден не покращив результат — див. README)",
                 ", ".join(g.name for g in bot.guards))
    if bot.sizing == "margin":
        lev = params.max_leverage
        log.info("Розмір угоди як повзунок Bybit: %.0f%% доступного балансу × %gx = позиція %.1fx від балансу; "
                 "ліквідація приблизно при русі %.1f%% проти позиції",
                 bot.margin_pct * 100, lev, bot.margin_pct * lev, 100 / max(bot.margin_pct * lev, 1e-9))
        if bot.margin_pct * lev > 3:
            log.warning("!!! Позиція %.1fx від балансу: денний рух BTC буває 5-10%% — висока ймовірність ліквідації",
                        bot.margin_pct * lev)
    if bot.mode == "always":
        log.info("Режим ЗАВЖДИ В РИНКУ (EMA %d/%d, лише лонг), плече %gx", bot.always_fast, bot.always_slow, bot.always_lev)
        if bot.always_lev > 3:
            log.warning("!!! Плече %gx у режимі always: у тестах 2023–26 при 5x $1000→$529, при 10x+ рахунок згорів",
                        bot.always_lev)
    log.info("Старт: %s, %s", "TESTNET" if testnet else "!!! MAINNET (реальні гроші) !!!",
             "LIVE" if args.live else "DRY-RUN")

    while True:
        try:
            bot.step()
        except Exception:
            log.exception("Помилка проходу")
        if not args.loop:
            break
        if bot.mode in ("volume", "consensus"):   # годинний режим: щогодини через хвилину після закриття свічки
            now = datetime.now(timezone.utc)
            wait = 3600 - (now.minute * 60 + now.second) + 60
        else:
            wait = seconds_to_next_run()
        log.info("Наступний прохід через %.1f год", wait / 3600)
        time.sleep(wait)


if __name__ == "__main__":
    main()
