"""Стійкість Consensus 4h (рівні ваги): сусідні пороги/стопи/трейли, по роках, монети HOLD (LTC, DOT, BCH)."""
import numpy as np
import pandas as pd

import indicators as ind
import intraday as it
from research_consensus import AGG

GROUPS = {"BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "альти": ["XRPUSDT", "DOGEUSDT", "LINKUSDT", "ADAUSDT", "AVAXUSDT"],
          "HOLD (не бачені)": ["LTCUSDT", "DOTUSDT", "BCHUSDT"]}
D = {}
for g in GROUPS.values():
    for s in g:
        df = it.load_h(s).resample("4h").agg(AGG).dropna()
        D[s] = (df, ind.votes(df).mean(axis=1))


def sig(df, sc, thr, stop):
    a = it.atr(df).to_numpy(); s = sc.to_numpy(); c = df.close.to_numpy(); out = {}
    for i in range(1, len(df)):
        for sd in (1, -1):
            if sd * s[i] > thr and not sd * s[i - 1] > thr:
                out[i] = it.Sig(sd, np.nan, c[i] - sd * stop * a[i], np.nan, 1, 30)
    return out


def run(thr=0.7, stop=2.0, trail=3.0):
    res = {}
    for g, syms in GROUPS.items():
        T = pd.concat([it.backtest(D[s][0], sig(D[s][0], D[s][1], thr, stop), start="2023-03-01", trail_k=trail,
                                   bar_hours=4)[1] for s in syms])
        res[g] = T.groupby(T.entry.dt.year).R.sum()
    return res


print("=== по роках, поріг 0.7, стоп 2 ATR, трейл 3 ATR (сума R) ===")
for g, r in run().items():
    print(f"  {g:18s} " + "  ".join(f"{y}: {v:+6.1f}" for y, v in r.items()))
print("\n=== сусіди (сума R 2023–24 | 2025–26) ===")
for thr in (0.6, 0.7, 0.8):
    for stop in (1.5, 2.0, 3.0):
        for trail in (2.0, 3.0, 4.0):
            r = run(thr, stop, trail)
            print(f"  поріг {thr} стоп {stop} трейл {trail}: " + "   ".join(
                f"{g[:11]}: {x[x.index < 2025].sum():+6.1f} | {x[x.index >= 2025].sum():+6.1f}" for g, x in r.items()))
