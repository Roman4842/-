"""Наскільки результат залежить від випадкових «хвостів» свічок (різниця бірж / mark price):
30 прогонів, у кожному high/low зсунуті випадково на ±0.3%. Правила Bybit. python wick_mc.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backtest import load_csv
from grow_max import SPECS

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
CONFIGS = {"safe 2%×2x": (0.02, 2), "moderate 5%×5x": (0.05, 5), "aggressive 10%×10x": (0.10, 10),
           "max 20%×10x": (0.20, 10)}


def run(args):
    cfg, seed, start = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    rng = np.random.default_rng(seed)
    data = {}
    for s in SYMS:
        d = load_csv(f"data/{s}_1d.csv", start="2021-06-01", end="2026-12-05").copy()
        if seed:
            j = rng.uniform(-0.003, 0.003, (len(d), 2))
            d["high"] = np.maximum(d["high"] * (1 + j[:, 0]), d[["open", "close"]].max(axis=1))
            d["low"] = np.minimum(d["low"] * (1 + j[:, 1]), d[["open", "close"]].min(axis=1))
        data[s] = d
    r, lev = CONFIGS[cfg]
    ex = BybitSim(data, 105.28, specs=SPECS)
    bot = Bot(ex, symbols=SYMS, params=Params(**{**PARAMS.to_dict(), "risk_per_trade": r, "max_leverage": lev}),
              dry_run=False, state_file=None, use_limit=False)
    for t in sorted(data["BTCUSDT"].index):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            bot.step()
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start]
    return cfg, start, eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100


if __name__ == "__main__":
    jobs = [(c, s, st) for st in ("2023-01-01", "2025-01-01") for c in CONFIGS for s in range(31)]
    with ProcessPoolExecutor() as pool:
        res = pd.DataFrame(list(pool.map(run, jobs)), columns=["cfg", "start", "fin", "dd"])
    for st, g in res.groupby("start"):
        print(f"\n=== $105.28 з {st}, BTC+ETH+SOL, 30 варіантів хвостів (±0.3%) ===")
        for c in CONFIGS:
            x = g[g.cfg == c]
            q = x.fin.quantile([0.1, 0.5, 0.9])
            print(f"  {c:20s} гірші 10%: ${q[0.1]:6.0f}   медіана: ${q[0.5]:6.0f}   кращі 10%: ${q[0.9]:6.0f}   "
                  f"в мінусі {(x.fin < 105.28).mean()*100:3.0f}% варіантів   медіанна просадка {x.dd.median():4.0f}%")
