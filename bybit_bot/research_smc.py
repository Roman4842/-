"""Внутрішньоденні стратегії (Smart Money Concepts + пробій) на годинних свічках, комісії Bybit.
Варіанти зафіксовані ЗАЗДАЛЕГІДЬ. DEV = BTC/ETH/SOL 2023–24 (тут вибираємо),
TEST = BTC/ETH/SOL 2025–26, HOLD = 8 інших монет 2023–26. python research_smc.py [rule]"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it

MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
OTHER = ["XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]
SETS = {"DEV": (MAIN, "2023-01-01", "2025-01-01"), "TEST": (MAIN, "2025-01-01", "2026-12-06"),
        "HOLD": (OTHER, "2023-01-01", "2026-12-06")}
NAN = float("nan")
VARIANTS = {
    "пробій 24г, вихід за часом": ("strat_breakout", dict(n=24)),
    "пробій 48г, вихід за часом": ("strat_breakout", dict(n=48)),
    "пробій 96г, вихід за часом": ("strat_breakout", dict(n=96, max_bars=120)),
    "пробій 48г, ціль 2R": ("strat_breakout", dict(n=48, rr=2.0)),
    "зняття ліквідності 24г, 1.5R, тренд": ("strat_sweep", dict(n=24, rr=1.5)),
    "зняття ліквідності 24г, 3R, тренд": ("strat_sweep", dict(n=24, rr=3.0)),
    "зняття ліквідності 72г, 2R, тренд": ("strat_sweep", dict(n=72, rr=2.0)),
    "зняття ліквідності 72г, 2R, без тренду": ("strat_sweep", dict(n=72, rr=2.0, with_trend=False)),
    "FVG 1.5R": ("strat_fvg", dict(rr=1.5)),
    "FVG 3R": ("strat_fvg", dict(rr=3.0)),
    "VWAP 1.5R": ("strat_vwap", dict(rr=1.5)),
    "VWAP 2.5R": ("strat_vwap", dict(rr=2.5)),
}
RULE = sys.argv[1] if len(sys.argv) > 1 else None
BH = {None: 1.0, "15min": 0.25, "4h": 4.0}.get(RULE, 1.0)


def one(args):
    name, sym, a, b = args
    fn, kw = VARIANTS[name]
    kw = dict(kw); bkw = kw.pop("bt", {})
    df = it.load_h(sym, RULE) if RULE != "15min" else it.load_15(sym)
    sig = getattr(it, fn)(df, **kw)
    e, t = it.backtest(df, sig, bar_hours=BH, start=a, end=b, **bkw)
    return name, sym, a, e.resample("1D").last().pct_change().dropna(), t


if __name__ == "__main__":
    jobs = [(n, s, a, b) for n in VARIANTS for k, (syms, a, b) in SETS.items() for s in syms]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(one, jobs))
    print(f"таймфрейм {RULE or '1h'}; ризик 1%/угоду; в клітинці: Sharpe | річних% | угод/день (усі монети) | виграшних% | середнє R")
    for name in VARIANTS:
        line = f"{name:40s}"
        for k, (syms, a, b) in SETS.items():
            rs = [r for (n, s, a_, r, t) in res if n == name and a_ == a and s in syms]
            ts = pd.concat([t for (n, s, a_, r, t) in res if n == name and a_ == a and s in syms])
            r = pd.concat(rs, axis=1).fillna(0).mean(axis=1)
            sh = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0
            cagr = ((1 + r).prod() ** (365 / len(r)) - 1) * 100
            days = (pd.Timestamp(b) - pd.Timestamp(a)).days
            line += f" | {k} {sh:5.2f} {cagr:6.0f}% {len(ts)/days:4.1f}/д {(ts.R > 0).mean()*100:3.0f}% {ts.R.mean():+.2f}R"
        print(line)
