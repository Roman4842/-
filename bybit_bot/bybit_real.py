"""Прогін справжнього бота за правилами Bybit (BybitSim) проти простого симулятора.
$105.28 (як на рахунку), усі профілі + повзунок. python bybit_real.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from backtest import load_csv
from grow_max import SPECS

CONFIGS = {   # назва: (sizing, ризик/повзунок, плече)
    "safe 2%×2x":       ("risk", 0.02, 2),
    "moderate 5%×5x":   ("risk", 0.05, 5),
    "aggressive 10%×10x": ("risk", 0.10, 10),
    "max 20%×10x":      ("risk", 0.20, 10),
    "повзунок 5%×25x":  ("margin", 0.05, 25),
    "повзунок 10%×25x": ("margin", 0.10, 25),
}
SETS = {"BTC": ["BTCUSDT"], "BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "11 монет": list(SPECS)}
STARTS = ["2023-01-01", "2025-01-01", "2026-01-01"]


def run(args):
    start, setname, cfg, strict = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim, SimExchange
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    syms = SETS[setname]
    data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)), end="2026-12-05")
            for s in syms}
    sizing, x, lev, *rest = CONFIGS[cfg]
    heat = rest[0] if rest else 0.0
    ex = (BybitSim if strict else SimExchange)(data, 105.28, specs=SPECS, **({} if strict else {"maker_entry": True}))
    p = Params(**{**PARAMS.to_dict(), "max_leverage": lev, **({"risk_per_trade": x} if sizing == "risk" else {})})
    bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, use_limit=False,
              sizing=sizing, margin_pct=x, max_heat=heat)
    errors = 0
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            acts = bot.step()
            errors += sum(a.get("action") == "error" for a in acts or [])
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq = eq[eq.index >= start]
    stops = sum(t.reason == "stop" for t in ex.trades)
    return (start, setname, cfg, strict, eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100,
            len(ex.trades), stops, ex.liquidated, errors)


if __name__ == "__main__":
    jobs = [(st, s, c, strict) for st in STARTS for s in SETS for c in CONFIGS for strict in (False, True)]
    with ProcessPoolExecutor() as pool:
        res = {r[:4]: r for r in pool.map(run, jobs)}
    for st in STARTS:
        for s in SETS:
            print(f"\n=== $105.28 з {st}, {s} ===   (простий сим → правила Bybit)")
            for c in CONFIGS:
                a, b = res[(st, s, c, False)], res[(st, s, c, True)]
                f = lambda r: "ЛІКВІДАЦІЯ" if r[8] else f"${r[4]:,.0f}"
                print(f"  {c:20s} {f(a):>11} → {f(b):>11}   просадка {b[5]:5.0f}%   угод {b[6]:3d} (стопів {b[7]}), помилок біржі {b[9]}")
