"""Ті самі сигнали з годинних свічок, але виконання (входи/стопи/цілі) по 15-хвилинних свічках:
точніший порядок подій усередині години. python check_15m.py [монети]"""
import sys

import numpy as np
import pandas as pd

import intraday as it

SYMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["BTCUSDT"]
STRATS = {"об'ємний пробій 96г 3×": ("strat_breakout", dict(n=96, max_bars=120, vol_mult=3.0)),
          "FVG 1.0R": ("strat_fvg", dict(rr=1.0)), "FVG 1.5R": ("strat_fvg", dict(rr=1.5)),
          "зняття ліквідності 72г 2R": ("strat_sweep", dict(n=72, rr=2.0))}
PER = {"2023–24": ("2023-01-01", "2025-01-01"), "2025–26": ("2025-01-01", "2026-12-06")}


def sh(e):
    r = e.resample("1D").last().pct_change().dropna()
    return r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.0


for name, (fn, kw) in STRATS.items():
    for pl, (a, b) in PER.items():
        line = f"{name:28s} {pl}"
        for s in SYMS:
            h, q = it.load_h(s), it.load_15(s)
            sig = getattr(it, fn)(h, **kw)
            e1, t1 = it.backtest(h, sig, start=a, end=b)
            e2, t2 = it.backtest(q, it.on_finer(sig, h, q), bar_hours=0.25, start=a, end=b)
            line += (f" | {s[:-4]}: 1г Sh {sh(e1):5.2f} {t1.R.mean():+.2f}R → 15хв Sh {sh(e2):5.2f} {t2.R.mean():+.2f}R"
                     f" (угод {len(t1)}→{len(t2)})")
        print(line)
