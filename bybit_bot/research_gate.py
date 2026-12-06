"""«Не торгувати тим, що зараз у мінусі»: щомісяця монета допускається, лише якщо стратегія на ній
за останні L місяців дала > 0 R. Лише минуле. 11 монет, обидві стратегії. python research_gate.py"""
import numpy as np
import pandas as pd

import indicators as ind
import intraday as it
from grow_max import SPECS
from research_consensus import AGG

COINS = list(SPECS)


def trades(sym):
    h = it.load_h(sym)
    v = it.backtest(h, it.strat_breakout(h, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02),
                    start="2023-01-01", be_r=1.0)[1]
    d = h.resample("4h").agg(AGG).dropna(); sc = ind.votes(d).mean(axis=1).to_numpy()
    a = it.atr(d).to_numpy(); c = d.close.to_numpy(); sig = {}
    for i in range(1, len(d)):
        for sd in (1, -1):
            if sd * sc[i] > 0.7 and not sd * sc[i - 1] > 0.7:
                sig[i] = it.Sig(sd, np.nan, c[i] - sd * 2 * a[i], np.nan, 1, 30)
    cs = it.backtest(d, sig, start="2023-01-01", trail_k=3.0, bar_hours=4)[1]
    return {"volume": v, "consensus": cs}


T = {s: trades(s) for s in COINS}
months = pd.period_range("2024-01", "2026-12", freq="M")
for strat in ("volume", "consensus", "обидві"):
    print(f"\n=== {strat}: 11 монет, 2024-01 → 2026-12 ===")
    for L in (0, 3, 6, 12):
        out = []
        for m in months:
            tot = 0.0
            for s in COINS:
                for st in (("volume", "consensus") if strat == "обидві" else (strat,)):
                    t = T[s][st]; mm = t.entry.dt.to_period("M")
                    if L:
                        past = t[(mm < m) & (mm >= m - L) & (t.exit.dt.to_period("M") < m)].R.sum()
                        if past <= 0:
                            continue
                    tot += t[mm == m].R.sum()
            out.append(tot)
        r = pd.Series(out, months)
        yr = r.groupby(r.index.year).sum()
        print(f"  {'без відбору' if not L else f'відбір за {L} міс':16s} усього {r.sum():+7.1f}R  "
              + "  ".join(f"{y}: {x:+6.1f}" for y, x in yr.items())
              + f"   мінус-місяців {(r < 0).mean()*100:3.0f}%  Sharpe {r.mean()/r.std()*np.sqrt(12):.2f}")
