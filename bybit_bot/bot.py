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
from datetime import datetime, timezone

from bybit_client import BybitClient, BybitError, round_step
from strategy import Params, add_indicators, entry_signal, exit_signal, position_qty, trail_stop

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# Параметри обрані walk-forward тестом (див. README_BOT.md)
PARAMS = Params(entry_len=30, exit_len=20, trend_len=50, atr_len=20,
                stop_atr=3.0, risk_per_trade=0.02, max_leverage=2.0, allow_short=True)

log = logging.getLogger("bot")


class Bot:
    def __init__(self, client: BybitClient, symbols=SYMBOLS, params: Params = PARAMS, dry_run: bool = True):
        self.c = client
        self.symbols = list(symbols)
        self.p = params
        self.dry = dry_run
        self.actions: list[dict] = []  # журнал рішень (для тестів і логів)

    def _act(self, kind: str, **kw):
        rec = {"action": kind, **kw}
        self.actions.append(rec)
        log.info("%s%s", "[DRY] " if self.dry else "", json.dumps(rec, default=str))
        return rec

    def step(self) -> list[dict]:
        """Один прохід по всіх монетах. Викликати після закриття денної свічки."""
        self.actions = []
        equity = self.c.equity_usdt()
        per_symbol = equity / len(self.symbols)
        log.info("Капітал %.2f USDT, на монету %.2f", equity, per_symbol)
        for sym in self.symbols:
            try:
                self._handle(sym, per_symbol)
            except BybitError as e:
                log.error("%s: %s", sym, e)
                self._act("error", symbol=sym, error=str(e))
        return self.actions

    def _handle(self, sym: str, capital: float):
        df = self.c.klines(sym, "D", limit=max(300, self.p.trend_len * 3))
        d = add_indicators(df, self.p)
        row = d.iloc[-1]
        inst = self.c.instrument(sym)
        pos = self.c.position(sym)

        if pos["side"] != 0:
            side = pos["side"]
            if exit_signal(row, side):
                if not self.dry:
                    self.c.market_order(sym, -side, pos["size"], reduce_only=True)
                return self._act("exit", symbol=sym, side=side, qty=pos["size"], price=row["close"])
            cur = pos["stop"] if pos["stop"] else row["close"] - side * self.p.stop_atr * row["atr"]
            new_stop = round_step(trail_stop(side, cur, row, self.p), inst["tick"])
            better = (side > 0 and new_stop > cur) or (side < 0 and new_stop < cur) or pos["stop"] is None
            if better:
                if not self.dry:
                    self.c.set_stop(sym, new_stop)
                return self._act("trail_stop", symbol=sym, side=side, old=pos["stop"], new=new_stop)
            return self._act("hold", symbol=sym, side=side, stop=cur)

        sig = entry_signal(row, self.p)
        if sig == 0:
            return self._act("flat", symbol=sym, close=row["close"])
        price = row["close"]
        qty = round_step(position_qty(capital, price, row["atr"], self.p), inst["qty_step"])
        if qty < inst["min_qty"]:
            return self._act("skip_small", symbol=sym, qty=qty, min_qty=inst["min_qty"])
        stop = round_step(price - sig * self.p.stop_atr * row["atr"], inst["tick"])
        if not self.dry:
            self.c.set_leverage(sym, self.p.max_leverage)
            self.c.market_order(sym, sig, qty, stop_loss=stop)
        return self._act("enter", symbol=sym, side=sig, qty=qty, price=price, stop=stop)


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
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("bot.log")])
    testnet = os.environ.get("BYBIT_TESTNET", "1") != "0"
    client = BybitClient(os.environ.get("BYBIT_API_KEY", ""), os.environ.get("BYBIT_API_SECRET", ""),
                         testnet=testnet)
    bot = Bot(client, dry_run=not args.live)
    log.info("Старт: %s, %s", "TESTNET" if testnet else "!!! MAINNET (реальні гроші) !!!",
             "LIVE" if args.live else "DRY-RUN")

    while True:
        try:
            bot.step()
        except Exception:
            log.exception("Помилка проходу")
        if not args.loop:
            break
        wait = seconds_to_next_run()
        log.info("Наступний прохід через %.1f год", wait / 3600)
        time.sleep(wait)


if __name__ == "__main__":
    main()
