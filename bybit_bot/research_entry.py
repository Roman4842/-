"""Вхід лімітним ордером на відкаті після пробою: ціна = close − k×ATR (для лонга), діє N днів.
Краща ціна і комісія maker, але частина сильних пробоїв без відкату буде пропущена.
python research_entry.py"""
import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE
from bot import PARAMS
from research_pros import DATA, SETS, score
from strategy import add_indicators, entry_signal, exit_signal, trail_stop

MAKER = 0.0002


def run(df, p, k=0.0, days=1, start=None, end=None):
    d = add_indicators(df, p)
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    cash, side, qty, ent, stop = 1000.0, 0, 0.0, 0.0, 0.0
    order, pend_exit, eq = None, False, []   # order = (side, limit, stop, qty, днів лишилось)
    for i in range(1, len(d)):
        if pend_exit and side:
            px = o[i] * (1 - SLIPPAGE * side)
            cash += side * qty * (px - ent) - qty * px * TAKER_FEE; side = 0
        pend_exit = False
        if order and not side:
            sd, lim, st, q, left = order
            if k == 0:
                side, qty, stop = sd, q, st
                ent = o[i] * (1 + SLIPPAGE * sd); cash -= q * ent * TAKER_FEE; order = None
            elif (sd > 0 and l[i] <= lim) or (sd < 0 and h[i] >= lim):
                side, qty, stop = sd, q, st
                ent = min(o[i], lim) if sd > 0 else max(o[i], lim); cash -= q * ent * MAKER; order = None
            else:
                order = (sd, lim, st, q, left - 1) if left > 1 else None
        if side and ((side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop)):
            px = (min(o[i], stop) if side > 0 else max(o[i], stop)) * (1 - SLIPPAGE * side)
            cash += side * qty * (px - ent) - qty * px * TAKER_FEE; side = 0
        if side:
            cash -= qty * c[i] * FUNDING_PER_8H * 3
        e = cash + (side * qty * (c[i] - ent) if side else 0)
        eq.append((d.index[i], e))
        row = d.iloc[i]
        if side:
            if exit_signal(row, side):
                pend_exit = True
            else:
                stop = trail_stop(side, stop, row, p)
        else:
            sg = entry_signal(row, p)
            if sg:
                q = min(e * p.risk_per_trade / (p.stop_atr * row["atr"]), e * p.max_leverage / row["close"])
                order = (sg, row["close"] - sg * k * row["atr"], row["close"] - sg * p.stop_atr * row["atr"], q, days)
    s = pd.Series(dict(eq))
    return s[(s.index >= start) & (s.index < end)] if start else s


VARIANTS = {"ринком (зараз)": (0, 1), "лімітка −0.25 ATR, 1 день": (0.25, 1), "лімітка −0.25 ATR, 3 дні": (0.25, 3),
            "лімітка −0.5 ATR, 3 дні": (0.5, 3), "лімітка −1 ATR, 5 днів": (1.0, 5), "лімітка по close, 1 день": (0.0001, 1)}

if __name__ == "__main__":
    for name, (k, n) in VARIANTS.items():
        line = f"{name:28s}"
        for key, (syms, a, b) in SETS.items():
            sh, cagr, dd = score([r for r in (run(DATA[s], PARAMS, k, n, a, b).pct_change().dropna() for s in syms) if len(r) > 30])
            line += f" | {key} Sh {sh:5.2f} {cagr:5.1f}% {dd:5.1f}%"
        print(line)
