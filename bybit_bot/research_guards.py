"""Захисні агенти: справжній бот на симуляторі з правилами Bybit.
Кожен охоронець приймається лише якщо покращує (річний дохід / просадку) у DEV, HOLD і RECENT.
python research_guards.py [профіль: aggressive|max|safe]"""
import logging
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backtest import load_csv
from grow_max import SPECS

ALL = list(SPECS)
SETS = {"DEV": (ALL[:3], "2018-01-01", "2023-01-01"),
        "HOLD": (ALL[3:], "2018-01-01", "2026-12-05"),
        "RECENT": (ALL, "2023-01-01", "2026-12-05")}
PROF = {"safe": (0.02, 2), "aggressive": (0.10, 10), "max": (0.20, 10), "slider": (0.05, 25)}
VARIANTS = ["", "volatility", "volatility:2.5:0.5", "market", "shock:1.0:0.5", "drawdown", "drawdown:0.10:0.75"]


def run(args):
    setname, guards, prof, *tp = args
    import bot as botmod
    from bot import Bot, PARAMS
    from guards import build_guards
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    syms, start, end = SETS[setname]
    data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)), end=end)
            for s in syms}
    if "market" in guards and "BTCUSDT" not in data:   # охоронцю ринку потрібен BTC (не торгуємо ним)
        data["BTCUSDT"] = load_csv("data/BTCUSDT_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)), end=end)
    r, lev = PROF[prof]
    ex = BybitSim(data, 1000.0, specs=SPECS)
    sl = prof == "slider"   # повзунок 5% × 25x + ліміт ризику 20%
    p = Params(**{**PARAMS.to_dict(), "max_leverage": lev, **({} if sl else {"risk_per_trade": r})})
    bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False,
              guards=build_guards(guards), tp_r=tp[0] if tp else 0.0, tp_frac=tp[1] if tp else 0.5, **({"sizing": "margin", "margin_pct": r, "max_heat": 0.2} if sl else {}))
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            bot.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq = eq[eq.index >= start]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (max(eq.iloc[-1], 1e-9) / eq.iloc[0]) ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    pnl = np.array([t.pnl for t in ex.trades])
    win = (pnl > 0).mean() * 100 if len(pnl) else 0
    return setname, guards, cagr * 100, dd * 100, len(pnl), win, ex.liquidated


if __name__ == "__main__":
    prof = sys.argv[1] if len(sys.argv) > 1 else "aggressive"
    jobs = [(s, g, prof) for g in VARIANTS for s in SETS]
    with ProcessPoolExecutor() as pool:
        res = {(r[0], r[1]): r for r in pool.map(run, jobs)}
    print(f"Профіль {prof}: річний дохід% / макс. просадка% / угод / виграшних% (правила Bybit)")
    base = {s: res[(s, "")][2] / abs(res[(s, "")][3]) for s in SETS}
    for g in VARIANTS:
        line, ok = f"{g or 'без охоронців':34s}", True
        for s in SETS:
            _, _, c, dd, n, w, liq = res[(s, g)]
            q = c / abs(dd) if dd else 0
            ok &= q > base[s] * 1.02 or not g
            line += f" | {s} {c:6.1f}% {dd:6.1f}% {n:4d} {w:4.0f}%{' ЛІКВ' if liq else ''}"
        print(line + ("" if not g else ("   ✅ приймається" if ok else "   ❌")))
