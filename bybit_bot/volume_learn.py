"""Справжній бот (BybitSim, правила Bybit, $105.28) з самонавчанням проти фіксованих налаштувань.
python volume_learn.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import intraday as it
from grow_max import SPECS

SYMS = {"BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "XRP+DOGE+LINK": ["XRPUSDT", "DOGEUSDT", "LINKUSDT"]}
VARIANTS = {"фіксовані (фільтр імпульсу)": dict(vol_min_body=2.05, vol_min_brk=1.02),
            "без фільтра": dict(),
            "навчання 12 міс": dict(vol_min_body=2.05, vol_min_brk=1.02, learn_months=12),
            "навчання 6 міс": dict(vol_min_body=2.05, vol_min_brk=1.02, learn_months=6)}


def run(args):
    start, setname, risk, var = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    syms = SYMS[setname]
    data = {s: it.load_h(s) for s in syms}
    ex = BybitSim(data, 105.28, specs=SPECS, bar_hours=1.0)
    b = Bot(ex, symbols=syms, params=Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": 10}),
            dry_run=False, state_file=None, use_limit=False, mode="volume", **VARIANTS[var])
    learned = []
    for t in data[syms[0]].index:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            for a in b.step():
                if a["action"] == "learn":
                    learned.append((a["month"], a["vol_n"], a["vol_mult"], a["min_body"], a["min_brk"]))
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start]
    yr = eq.resample("YE").last()
    return start, setname, risk, var, eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100, len(ex.trades), ex.liquidated, yr, learned


if __name__ == "__main__":
    jobs = [(st, s, r, v) for st in ("2024-01-01", "2025-01-01") for s in SYMS for r in (0.05, 0.08) for v in VARIANTS]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(run, jobs))
    pd.to_pickle(res, "/tmp/claude-0/s/789596385157/scratchpad/learn_res.pkl")
    cur = None
    for st, s, r, v, fin, dd, n, liq, yr, learned in res:
        if (st, s, r) != cur:
            cur = (st, s, r); print(f"\n=== $105.28 з {st}, {s}, ризик {r*100:.0f}% (BybitSim) ===")
        ys = "  ".join(f"{d.year}: ${x:,.0f}" for d, x in yr.items())
        print(f"  {v:28s} {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>9}  просадка {dd:4.0f}%  угод {n:3d}   [{ys}]")
