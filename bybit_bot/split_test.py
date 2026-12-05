"""Рівніша крива: гроші ділимо між різними стратегіями (на Bybit — окремі субрахунки).
Кожна стратегія — справжній бот на BybitSim. python split_test.py"""
import itertools
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from backtest import load_csv
from grow_max import SPECS

MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
ALTS = ["XRPUSDT", "DOGEUSDT", "LINKUSDT"]
LEGS = {"денний пробій (BTC+ETH+SOL)": ("daily", MAIN), "годинний+навчання (BTC+ETH+SOL)": ("volume", MAIN),
        "годинний+навчання (XRP+DOGE+LINK)": ("volume", ALTS)}


def leg(args):
    kind, syms, start, risk = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    p = Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": 10})
    if kind == "daily":
        data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)), end="2026-12-05")
                for s in syms}
        ex = BybitSim(data, 100.0, specs=SPECS)
        b = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False)
        times = sorted(set().union(*[set(d.index) for d in data.values()]))
    else:
        data = {s: it.load_h(s) for s in syms}
        ex = BybitSim(data, 100.0, specs=SPECS, bar_hours=1.0)
        b = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False, mode="volume",
                vol_min_body=2.05, vol_min_brk=1.02, learn_months=6)
        times = data[syms[0]].index
    for t in times:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            b.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq.index = pd.DatetimeIndex(eq.index).tz_localize(None) if getattr(eq.index, "tz", None) else pd.DatetimeIndex(eq.index)
    eq = eq[eq.index >= start].resample("1D").last().ffill()
    return (kind, tuple(syms), start, risk), eq / 100.0


def stats(eq, cap=105.28):
    eq = eq * cap
    m = eq.resample("ME").last().pct_change().dropna()
    return eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100, (m < 0).mean() * 100, m.min() * 100


if __name__ == "__main__":
    jobs = [(k, tuple(s), st, r) for k, s in LEGS.values() for st in ("2024-01-01", "2025-01-01") for r in (0.05, 0.08)]
    with ProcessPoolExecutor() as pool:
        R = dict(pool.map(leg, jobs))
    pd.to_pickle(R, "/tmp/claude-0/s/789596385157/scratchpad/split_legs.pkl")
    names = list(LEGS)
    for st in ("2024-01-01", "2025-01-01"):
        for r in (0.05, 0.08):
            print(f"\n=== $105.28 з {st}, ризик {r*100:.0f}% (кожна нога — справжній бот на BybitSim) ===")
            curves = {n: R[(LEGS[n][0], tuple(LEGS[n][1]), st, r)] for n in names}
            for k in (1, 2, 3):
                for combo in itertools.combinations(names, k):
                    df = pd.concat([curves[n] for n in combo], axis=1).ffill().dropna()
                    eq = df.mean(axis=1)     # рівні частки капіталу
                    fin, dd, neg, worst = stats(eq)
                    print(f"  {' + '.join(combo):95s} ${fin:6,.0f}  просадка {dd:4.0f}%  мінус-місяців {neg:3.0f}%  гірший місяць {worst:4.0f}%")
