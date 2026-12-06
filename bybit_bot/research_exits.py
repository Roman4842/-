"""Виходи: часткова фіксація прибутку (50% позиції на +N R) і стоп за часом
(вийти, якщо за N днів угода не дала +1R). Варіанти зафіксовані заздалегідь.
python research_exits.py"""
import numpy as np
import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE
from bot import PARAMS
from research_pros import DATA, SETS, score
from strategy import add_indicators, entry_signal, exit_signal, trail_stop


def run(df, p, tp_r=0.0, tp_frac=0.5, time_days=0, start=None, end=None):
    d = add_indicators(df, p)
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    cash, side, qty, ent, stop, risk_px, took, age = 1000.0, 0, 0.0, 0.0, 0.0, 0.0, False, 0
    pend, pend_exit, eq = 0, False, []

    def close(px_raw, q):
        nonlocal cash, qty, side
        px = px_raw * (1 - SLIPPAGE * side)
        cash += side * q * (px - ent) - q * px * TAKER_FEE
        qty -= q
        if qty <= 1e-12:
            side, qty = 0, 0.0

    for i in range(1, len(d)):
        prev = d.iloc[i - 1]
        if pend_exit and side:
            close(o[i], qty)
        pend_exit = False
        if pend and not side:
            eqv = cash
            q = min(eqv * p.risk_per_trade / (p.stop_atr * prev["atr"]), eqv * p.max_leverage / prev["close"])
            side, qty = pend, q
            ent = o[i] * (1 + SLIPPAGE * side)
            cash -= q * ent * TAKER_FEE
            stop = prev["close"] - side * p.stop_atr * prev["atr"]
            risk_px, took, age = p.stop_atr * prev["atr"], False, 0
        pend = 0
        if side:
            if (side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop):
                close(min(o[i], stop) if side > 0 else max(o[i], stop), qty)
            elif tp_r and not took:
                tgt = ent + side * tp_r * risk_px
                if (side > 0 and h[i] >= tgt) or (side < 0 and l[i] <= tgt):
                    close(max(o[i], tgt) if side > 0 else min(o[i], tgt), qty * tp_frac)
                    took = True
        if side:
            cash -= qty * c[i] * FUNDING_PER_8H * 3
            age += 1
        e = cash + (side * qty * (c[i] - ent) if side else 0)
        eq.append((d.index[i], e))
        if e <= 0:
            break
        row = d.iloc[i]
        if side:
            if exit_signal(row, side) or (time_days and age >= time_days and side * (c[i] - ent) < risk_px):
                pend_exit = True
            else:
                stop = trail_stop(side, stop, row, p)
        else:
            pend = entry_signal(row, p)
    s = pd.Series(dict(eq))
    return s[(s.index >= start) & (s.index < end)] if start else s


VARIANTS = {"база": {}, "TP 50% на 2R": {"tp_r": 2}, "TP 50% на 3R": {"tp_r": 3}, "TP 50% на 5R": {"tp_r": 5},
            "стоп за часом 10 дн": {"time_days": 10}, "стоп за часом 20 дн": {"time_days": 20}}

if __name__ == "__main__":
    print(f"{'варіант':22s}" + "".join(f"{k:>28s}" for k in SETS))
    for name, kw in VARIANTS.items():
        line = f"{name:22s}"
        for k, (syms, a, b) in SETS.items():
            rets = [run(DATA[s], PARAMS, start=a, end=b, **kw).pct_change().dropna() for s in syms]
            sh, cagr, dd = score([r for r in rets if len(r) > 30])
            line += f"   Sh {sh:5.2f} {cagr:6.1f}% {dd:6.1f}%"
        print(line)
