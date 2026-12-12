"""Перевірка агента страху/жадібності за тим самим протоколом:
DEV = BTC/ETH/SOL 2018–22, HOLD = 7 монет, що не використовувались при підборі (2018–26),
RECENT = BTC/ETH/SOL 2023–26. Приймається лише те, що покращує Sharpe у ВСІХ трьох.
python research_agents.py
"""
import numpy as np
import pandas as pd

from agents import Coordinator, FearGreedAgent, fng_from_csv, gate_series
from backtest import load_csv, run_backtest
from bot import PARAMS

DEV = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
HOLD = ["XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]
DATA = {s: load_csv(f"data/{s}_1d.csv", start="2017-03-01", end="2026-12-05") for s in DEV + HOLD}
FNG = fng_from_csv()
IDX = pd.date_range("2017-03-01", "2026-12-05", freq="D")

VARIANTS = {"0. Без агентів (зараз)": None}
for rule in ["contrarian", "follow", "half"]:
    for lo, hi in [(20, 80), (25, 75), (15, 85)]:
        if rule == "follow" and (lo, hi) != (20, 80):
            continue
        name = f"{rule} {lo}/{hi}" if rule != "follow" else "follow >50/<50"
        VARIANTS[name] = gate_series(IDX, Coordinator([FearGreedAgent(FNG, rule, greed=hi, fear=lo)], journal=None))


def port(syms, gate, a, b):
    rets = pd.DataFrame({s: run_backtest(DATA[s], PARAMS, gate=gate).equity.pct_change() for s in syms})[a:b]
    r = rets.mean(axis=1, skipna=True).dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    return (round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), round(((eq / eq.cummax()) - 1).min() * 100, 1),
            round(r.mean() / r.std() * np.sqrt(365), 2))


rows = []
for name, gate in VARIANTS.items():
    res = [port(DEV, gate, "2018", "2022"), port(HOLD, gate, "2018", "2026"), port(DEV, gate, "2023", "2026")]
    rows.append((name, res))
base = [r[2] for r in rows[0][1]]
print(f"{'варіант':24s} | {'DEV 2018-22':^22s} | {'HOLD 7 монет':^22s} | {'RECENT 2023-26':^22s} | прийняти?")
for name, res in rows:
    ok = all(r[2] > b for r, b in zip(res, base)) and name != rows[0][0]
    cells = " | ".join(f"{c:5.1f}% {d:6.1f}% Sh {sh:4.2f}" for c, d, sh in res)
    print(f"{name:24s} | {cells} | {'✅' if ok else ('—' if name == rows[0][0] else '❌')}")
