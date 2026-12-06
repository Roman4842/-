"""Який ризик на угоду дає найбільше? Справжній бот (volume + самонавчання) на BybitSim, $105.28,
плече до 25x, ризик 10–30%, чотири різні дати старту. python risk_learn.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import intraday as it
from grow_max import SPECS

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
RISKS = (0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
STARTS = ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01")


def run(args):
    start, risk = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    data = {s: it.load_h(s) for s in SYMS}
    ex = BybitSim(data, 105.28, specs=SPECS, bar_hours=1.0)
    b = Bot(ex, symbols=SYMS, params=Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": 25}),
            dry_run=False, state_file=None, use_limit=False, mode="volume", vol_min_body=2.05, vol_min_brk=1.02,
            learn_months=6)
    for t in data[SYMS[0]].index:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            b.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start]
    return start, risk, eq.iloc[-1], eq.min(), (eq / eq.cummax() - 1).min() * 100, ex.liquidated, len(ex.trades)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(run, [(s, r) for s in STARTS for r in RISKS]))
    pd.to_pickle(res, "/tmp/claude-0/s/789596385157/scratchpad/risk_learn.pkl")
    for s in STARTS:
        print(f"\n=== $105.28 з {s} до 2026-12-05, BTC+ETH+SOL, volume + самонавчання (BybitSim, плече до 25x) ===")
        for st, r, fin, low, dd, liq, n in res:
            if st == s:
                print(f"  ризик {r*100:3.0f}%:  {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>10}   найнижче ${low:6,.0f}   просадка {dd:4.0f}%   угод {n}")
