"""Від мінімального до максимального ризику з реальною ліквідацією Bybit.

Для кожної комбінації (ризик на угоду, стеля плеча) бот стартує з кожного
кварталу 2018–2025 і торгує рік по реальній історії. Рахуємо, як часто
рік закінчується ліквідацією, втратою половини, і який типовий результат.
python max_sweep.py
"""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

from backtest import load_csv
from bot import PARAMS, SYMBOLS
from portfolio import Sleeve, run_multi
from strategy import Params

DATA = {s: load_csv(f"data/{s}_1d.csv", start="2017-01-01", end="2026-12-05") for s in SYMBOLS}
RISKS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00]
LEVS = [2, 5, 10, 25, 50, 100]
STARTS = pd.date_range("2018-01-01", "2025-10-01", freq="QS")


def one(args):
    risk, lev = args
    p = Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": lev})
    outs, liq = [], 0
    for st in STARTS:
        end = st + pd.DateOffset(years=1)
        d = {s: df[(df.index >= st - pd.Timedelta(days=300)) & (df.index < end)] for s, df in DATA.items()}
        d = {s: x for s, x in d.items() if len(x) > 0}
        r = run_multi(d, [Sleeve(s, p) for s in d], start=str(st.date()))
        outs.append(r.equity.iloc[-1] / r.equity.iloc[0] - 1)
        liq += getattr(r, "liquidated", False)
    o = np.array(outs) * 100
    full = run_multi(DATA, [Sleeve(s, p) for s in SYMBOLS], start="2018-01-01")
    m = full.metrics()
    return dict(risk=risk, lev=lev, med=np.median(o), bad=np.percentile(o, 10), good=np.percentile(o, 90),
                p_liq=liq / len(STARTS) * 100, p_half=(o <= -50).mean() * 100, p_loss=(o < 0).mean() * 100,
                hist_final=full.equity.iloc[-1] / 1000, hist_dd=m["max_dd_%"],
                hist_liq=getattr(full, "liquidated", False))


if __name__ == "__main__":
    jobs = [(r, l) for l in LEVS for r in RISKS]
    with ProcessPoolExecutor() as ex:
        res = pd.DataFrame(list(ex.map(one, jobs, chunksize=2)))
    res.to_csv("max_sweep_results.csv", index=False)
    for lev, g in res.groupby("lev"):
        print(f"\n=== Плече до {lev}x ===   (рік торгівлі, старт з кожного кварталу 2018–2025: {len(STARTS)} спроб)")
        print(f"{'ризик':>6} | {'типовий рік':>11} {'поганий(10%)':>12} {'добрий(90%)':>11} | {'збиток':>6} {'-50%+':>6} {'ЛІКВІД.':>7} | 2018-26: 1000 USDT → (макс. просадка)")
        for _, x in g.iterrows():
            fin = "ЛІКВІДАЦІЯ" if x.hist_liq else f"{x.hist_final*1000:,.0f} ({x.hist_dd:.0f}%)"
            print(f"{x.risk*100:5.0f}% | {x.med:10.0f}% {x.bad:11.0f}% {x.good:10.0f}% | {x.p_loss:5.0f}% {x.p_half:5.0f}% {x.p_liq:6.0f}% | {fin}")
