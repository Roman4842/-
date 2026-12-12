"""Стопи як на біржі: та сама торгівля, але стопи/ліквідація перевіряються по ГОДИННИХ свічках.
Порівняння з денним симулятором. python hourly_check.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from backtest import load_csv
from grow_max import SPECS

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
CONFIGS = {"safe 2%×2x": ("risk", 0.02, 2, 0), "aggressive 10%×10x": ("risk", 0.10, 10, 0),
           "max 20%×10x": ("risk", 0.20, 10, 0), "повзунок 5%×25x+heat20": ("margin", 0.05, 25, 0.2),
           "повзунок 10%×25x+heat20": ("margin", 0.10, 25, 0.2)}


def run(args):
    cfg, hourly, start, syms = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim, HourlyBybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    data = {s: load_csv(f"data/{s}_1d.csv", start="2021-06-01", end="2026-12-05") for s in syms}
    sizing, x, lev, heat = CONFIGS[cfg]
    if hourly:
        h = {s: pd.read_csv(f"data/intraday/{s}_1h.csv", parse_dates=["timestamp"]).set_index("timestamp") for s in syms}
        ex = HourlyBybitSim(data, h, 105.28, specs=SPECS)
    else:
        ex = BybitSim(data, 105.28, specs=SPECS)
    p = Params(**{**PARAMS.to_dict(), "max_leverage": lev, **({"risk_per_trade": x} if sizing == "risk" else {})})
    bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False,
              sizing=sizing, margin_pct=x, max_heat=heat)
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            bot.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start]
    return cfg, hourly, start, "+".join(s[:-4] for s in syms), eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100, \
        len(ex.trades), sum(t.reason == "stop" for t in ex.trades), ex.liquidated


if __name__ == "__main__":
    jobs = [(c, hr, st, syms) for st in ("2023-01-01", "2025-01-01") for syms in (SYMS[:1], SYMS)
            for c in CONFIGS for hr in (False, True)]
    with ProcessPoolExecutor() as pool:
        res = {(r[0], r[1], r[2], r[3]): r for r in pool.map(run, jobs)}
    for st in ("2023-01-01", "2025-01-01"):
        for sy in ("BTC", "BTC+ETH+SOL"):
            print(f"\n=== $105.28 з {st}, {sy}: денні стопи → ГОДИННІ стопи (як на біржі) ===")
            for c in CONFIGS:
                a, b = res[(c, False, st, sy)], res[(c, True, st, sy)]
                f = lambda r: "ЛІКВІДАЦІЯ" if r[8] else f"${r[4]:,.0f}"
                print(f"  {c:26s} {f(a):>11} → {f(b):>11}   просадка {a[5]:4.0f}% → {b[5]:4.0f}%   угод {a[6]} → {b[6]}")
