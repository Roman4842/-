"""Методи відомих системних трейдерів — перевірка на історії (заздалегідь зафіксовані варіанти).
  * Turtle pyramiding (Деннис/Еккхардт): докупка юніта кожні step×ATR у плюс, до N юнітів,
    стоп усіх юнітів підтягується до (остання докупка − stop_atr×ATR).
  * Kelly (Е. Торп): f* = W − (1−W)/R з угод базової системи → оптимальний ризик на угоду.
Набори: DEV (BTC/ETH/SOL 2018–22), HOLD (XRP/DOGE/ADA/LTC/LINK/AVAX/DOT/BCH, усі роки),
RECENT (усі 11 монет 2023–26). Приймається лише те, що краще за базу в УСІХ трьох.
python research_pros.py"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE, load_csv
from bot import PARAMS
from strategy import add_indicators, entry_signal, exit_signal, trail_stop

ALL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT",
       "LINKUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]
SETS = {"DEV": (ALL[:3], "2018-01-01", "2023-01-01"),
        "HOLD": (ALL[3:], "2018-01-01", "2026-12-05"),
        "RECENT": (ALL, "2023-01-01", "2026-12-05")}
DATA = {s: load_csv(f"data/{s}_1d.csv", start="2016-06-01") for s in ALL}


def run(df, p, units=1, step=1.0, unit_risk=1.0, start=None, end=None):
    """Один символ. unit_risk — ризик одного юніта у частках p.risk_per_trade."""
    d = add_indicators(df, p)
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    cash, side, qty, avg, stop, n_units, last_add = 1000.0, 0, 0.0, 0.0, 0.0, 0, 0.0
    pend, pend_exit, pend_add = 0, False, False
    trades, eq = [], []
    tr_pnl = 0.0
    for i in range(1, len(d)):
        t = d.index[i]
        prev = d.iloc[i - 1]
        if pend_exit and side:
            px = o[i] * (1 - SLIPPAGE * side); pnl = side * qty * (px - avg) - qty * px * TAKER_FEE
            cash += pnl; trades.append(tr_pnl + pnl); side = 0
        pend_exit = False
        eqv = cash + (side * qty * (prev["close"] - avg) if side else 0)
        unit_q = eqv * p.risk_per_trade * unit_risk / (p.stop_atr * prev["atr"]) if prev["atr"] > 0 else 0
        cap_q = eqv * p.max_leverage / prev["close"]
        if (pend and not side) or (pend_add and side):
            q = min(unit_q, max(0.0, cap_q - qty))
            if q > 0:
                s_ = pend if not side else side
                px = o[i] * (1 + SLIPPAGE * s_); f = q * px * TAKER_FEE; cash -= f
                if not side:
                    side, qty, avg, tr_pnl, n_units = s_, q, px, -f, 1
                    stop = prev["close"] - side * p.stop_atr * prev["atr"]
                else:
                    avg = (avg * qty + px * q) / (qty + q); qty += q; n_units += 1; tr_pnl -= f
                    new = px - side * p.stop_atr * prev["atr"]
                    stop = max(stop, new) if side > 0 else min(stop, new)
                last_add = px
        pend, pend_add = 0, False
        if side and ((side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop)):
            px = (min(o[i], stop) if side > 0 else max(o[i], stop)) * (1 - SLIPPAGE * side)
            pnl = side * qty * (px - avg) - qty * px * TAKER_FEE
            cash += pnl; trades.append(tr_pnl + pnl); side = 0
        if side:
            f = qty * c[i] * FUNDING_PER_8H * 3; cash -= f; tr_pnl -= f
        e = cash + (side * qty * (c[i] - avg) if side else 0)
        if e <= 0:
            eq.append((t, 0.0)); break
        eq.append((t, e))
        row = d.iloc[i]
        if side:
            if exit_signal(row, side):
                pend_exit = True
            else:
                stop = trail_stop(side, stop, row, p)
                if n_units < units and side * (c[i] - last_add) >= step * row["atr"]:
                    pend_add = True
        else:
            pend = entry_signal(row, p)
    s = pd.Series(dict(eq))
    if start:
        s = s[(s.index >= start) & (s.index < end)]
    return s, trades


def score(rets: list[pd.Series]):
    r = pd.concat(rets, axis=1).fillna(0).mean(axis=1)
    sh = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    return sh, (eq.iloc[-1] ** (1 / yrs) - 1) * 100, (eq / eq.cummax() - 1).min() * 100


VARIANTS = {   # units, step(ATR), unit_risk (частка базового ризику)
    "база (1 вхід)": (1, 1.0, 1.0),
    "черепахи 4×0.5N, юніт=ризик/4": (4, 0.5, 0.25),
    "черепахи 4×1N, юніт=ризик/2": (4, 1.0, 0.5),
    "черепахи 3×1N, юніт=ризик": (3, 1.0, 1.0),
    "черепахи 4×0.5N, юніт=ризик": (4, 0.5, 1.0),
}

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    p = PARAMS
    print(f"{'варіант':34s}" + "".join(f"{k:>26s}" for k in SETS))
    print(" " * 34 + "      Sharpe  річних%  просадка%" * 3)
    for name, (u, st, ur) in VARIANTS.items():
        line = f"{name:34s}"
        for k, (syms, a, b) in SETS.items():
            rets = []
            for s in syms:
                e, _ = run(DATA[s], p, u, st, ur, a, b)
                if len(e) > 30:
                    rets.append(e.pct_change().dropna())
            sh, cagr, dd = score(rets)
            line += f"   {sh:8.2f} {cagr:7.1f} {dd:9.1f}"
        print(line)
    # Kelly по угодах базової системи (усі монети, усі роки)
    tr = np.concatenate([np.array(run(DATA[s], p)[1]) for s in ALL])
    w, lo = tr[tr > 0], tr[tr <= 0]
    W, R = len(w) / len(tr), w.mean() / -lo.mean()
    k = W - (1 - W) / R
    print(f"\nKelly (Торп): угод {len(tr)}, виграшних {W*100:.0f}%, середній виграш/програш = {R:.2f}")
    print(f"  f* = {k*100:.1f}% капіталу під ризиком на угоду (повний Kelly), половина Kelly = {k*50:.1f}%.")
    print("  Це для НЕЗАЛЕЖНИХ угод; монети крипти рухаються разом, тож на портфель — ще ділити.")
