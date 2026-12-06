"""Як змінюються дохід і ризик залежно від ризику на угоду.
python risk_sweep.py
"""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

from backtest import load_csv
from bot import PARAMS, SYMBOLS
from portfolio import Sleeve, run_multi
from strategy import Params

DATA = {s: load_csv(f"data/{s}_1d.csv", start="2017-01-01", end="2026-12-05") for s in SYMBOLS}
RISKS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70]


def one(args):
    risk, lev = args
    p = Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": lev})
    r = run_multi(DATA, [Sleeve(s, p) for s in SYMBOLS], start="2018-01-01")
    m = r.metrics()
    eq = r.equity
    lev_used = 0  # оцінка: максимальне фактичне плече не рахуємо тут
    rets = eq.pct_change().dropna().to_numpy()
    rng = np.random.default_rng(7)
    yr, dd = [], []
    for _ in range(3000):
        st = rng.integers(0, len(rets) - 30, 13)
        idx = np.concatenate([np.arange(s, s + 30) for s in st])[:365]
        e = np.cumprod(1 + np.maximum(rets[idx], -1))
        yr.append(e[-1] - 1)
        dd.append((e / np.maximum.accumulate(e) - 1).min())
    yr, dd = np.array(yr) * 100, np.array(dd) * 100
    return dict(risk=risk, lev=lev, cagr=m["cagr_%"], dd_hist=m["max_dd_%"], final=round(eq.iloc[-1] / eq.iloc[0], 2),
                bad=np.percentile(yr, 5), typ=np.percentile(yr, 50), good=np.percentile(yr, 95),
                p_loss=(yr < 0).mean() * 100, p_half=(dd <= -50).mean() * 100, dd_typ=np.percentile(dd, 50),
                dd_bad=np.percentile(dd, 5))


if __name__ == "__main__":
    jobs = [(r, 2.0) for r in RISKS] + [(r, 20.0) for r in RISKS]
    with ProcessPoolExecutor() as ex:
        res = pd.DataFrame(list(ex.map(one, jobs)))
    for lev, g in res.groupby("lev"):
        print(f"\n=== Обмеження плеча {lev:g}x ===")
        print(f"{'ризик':>6} | {'історія 2018-26':^30} | {'Монте-Карло: рік':^34} | {'просадка за рік':^17} | {'шанс втратити':^9}")
        print(f"{'':>6} | {'дохід/рік':>9} {'макс.просад':>11} {'1000→':>8} | {'поганий':>8} {'типовий':>8} {'добрий':>8} {'збит.':>6} | {'типова':>7} {'погана':>8} | {'≥50%':>7}")
        for _, x in g.iterrows():
            print(f"{x.risk*100:5.0f}% | {x.cagr:8.1f}% {x.dd_hist:10.1f}% {x.final*1000:8.0f} | {x.bad:7.0f}% {x.typ:7.0f}% {x.good:7.0f}% {x.p_loss:5.0f}% | {x.dd_typ:6.0f}% {x.dd_bad:7.0f}% | {x.p_half:6.1f}%")
