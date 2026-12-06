"""Режим «завжди в ринку»: справжній бот на симуляторі Bybit. python grow_always.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from backtest import load_csv
from grow_max import SPECS


def run(args):
    start, cap, lev, syms = args
    import bot as botmod
    from bot import Bot
    from sim import SimExchange
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=100)), end="2026-12-05")
            for s in syms}
    ex = SimExchange(data, cap, specs=SPECS, maker_entry=True)
    bot = Bot(ex, symbols=syms, dry_run=False, state_file=None, use_limit=False, mode="always", always_lev=lev)
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            bot.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq = eq[eq.index >= start]
    wk = eq.resample("W").last().pct_change().dropna()
    return (start, cap, lev, "+".join(s[:-4] for s in syms), eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100,
            len(ex.trades), wk.max() * 100, wk.min() * 100, ex.liquidated)


if __name__ == "__main__":
    S3 = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    jobs = [(st, cap, lev, S3) for st in ["2023-01-01", "2025-01-01"] for cap in [1000, 100] for lev in [1, 2, 3, 5, 10]]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, jobs))
    for st, cap, lev, s, fin, dd, n, wmax, wmin, liq in res:
        print(f"з {st} ${cap:<5} плече {lev:>2}x {s}: → {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>10}  просадка {dd:5.0f}%  "
              f"угод {n:3d}  найкращий тиждень {wmax:+5.0f}%  найгірший {wmin:+5.0f}%")
