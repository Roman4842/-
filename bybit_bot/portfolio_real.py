"""Два субрахунки Bybit, кожен — справжній бот на BybitSim: volume+самонавчання і consensus (4h).
Гроші навпіл. python portfolio_real.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS

COINS = list(SPECS)
MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def leg(args):
    mode, syms, start, risk, cap = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    data = {s: it.load_h(s) for s in syms}
    ex = BybitSim(data, cap, specs=SPECS, bar_hours=1.0)
    kw = dict(vol_min_body=2.05, vol_min_brk=1.02, learn_months=6) if mode == "volume" else {}
    b = Bot(ex, symbols=syms, params=Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": 10}),
            dry_run=False, state_file=None, use_limit=False, mode=mode, **kw)
    for t in data[syms[0]].index:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            b.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start].resample("1D").last().ffill()
    return args, eq / cap, len(ex.trades)


def stats(eq):
    m = eq.resample("ME").last(); m = pd.concat([pd.Series([1.0], [eq.index[0]]), m]).pct_change().dropna()
    y = eq.resample("YE").last(); y = pd.concat([pd.Series([1.0], [eq.index[0]]), y]).pct_change().dropna()
    return (eq / eq.cummax() - 1).min() * 100, (m < 0).mean() * 100, "  ".join(f"{d.year}: {x*100:+.0f}%" for d, x in y.items())


if __name__ == "__main__":
    jobs = [(m, tuple(sy), st, r, cap) for m in ("volume", "consensus") for sy in (COINS, MAIN)
            for st in ("2024-01-01", "2025-01-01") for r in (0.05,) for cap in (52.64, 500.0)]
    with ProcessPoolExecutor() as pool:
        R = {a: (e, n) for a, e, n in pool.map(leg, jobs)}
    pd.to_pickle(R, "/tmp/claude-0/s/789596385157/scratchpad/portfolio_real.pkl")
    for cap in (52.64, 500.0):
        for sy, nm in ((tuple(COINS), "11 монет"), (tuple(MAIN), "BTC+ETH+SOL")):
            for st in ("2024-01-01", "2025-01-01"):
                print(f"\n=== {nm}, з {st}, ризик 5%, рахунок ${cap*2:,.0f} (два субрахунки навпіл) ===")
                ev, nv = R[("volume", sy, st, 0.05, cap)]; ec, nc = R[("consensus", sy, st, 0.05, cap)]
                both = pd.concat([ev, ec], axis=1).ffill().mean(axis=1)
                for name, e, n in (("лише volume+навчання", ev, nv), ("лише consensus", ec, nc), ("ОБИДВА", both, nv + nc)):
                    dd, neg, ys = stats(e)
                    print(f"  {name:22s} ${e.iloc[-1]*cap*2:8,.0f}  просадка {dd:4.0f}%  мінус-місяців {neg:3.0f}%  угод {n:4d}  [{ys}]")
