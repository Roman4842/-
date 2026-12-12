"""Розмір угоди як повзунок Bybit (% доступного балансу × плече). Справжній бот на симуляторі.
python grow_slider.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from backtest import load_csv
from grow_max import SPECS


def run(args):
    start, syms, lev, pct = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import SimExchange
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)), end="2026-12-05")
            for s in syms}
    ex = SimExchange(data, 105.28, specs=SPECS, maker_entry=True)
    if pct is None:   # порівняння: нинішній розмір від ризику (профіль max)
        p = Params(**{**PARAMS.to_dict(), "risk_per_trade": 0.20, "max_leverage": 10})
        bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False)
    else:
        p = Params(**{**PARAMS.to_dict(), "max_leverage": lev})
        bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False,
                  sizing="margin", margin_pct=pct)
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            bot.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq = eq[eq.index >= start]
    liqs = sum(t.reason == "LIQUIDATION" for t in ex.trades)
    return start, "+".join(s[:-4] for s in syms), lev, pct, eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100, len(ex.trades), ex.liquidated


if __name__ == "__main__":
    B, B3 = ["BTCUSDT"], ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    jobs = []
    for st in ["2023-01-01", "2025-01-01", "2026-06-01"]:
        for syms in (B, B3):
            jobs.append((st, syms, 10, None))
            for pct in (0.05, 0.10, 0.25, 0.50, 1.00):
                jobs.append((st, syms, 25, pct))
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, jobs))
    cur = None
    for st, s, lev, pct, fin, dd, n, liq in res:
        if (st, s) != cur:
            cur = (st, s)
            print(f"\n=== $105 з {st}, монети {s} ===")
        label = "зараз: ризик 20% до стопу" if pct is None else f"повзунок {pct*100:3.0f}% × {lev}x"
        print(f"  {label:28s} → {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>10}   просадка {dd:5.0f}%   угод {n}")
