"""Нові джерела прибутку, незалежні від пробою. Варіанти зафіксовані ЗАЗДАЛЕГІДЬ.
  williams  — Ларрі Вільямс: вхід стоп-ордером на open ± k×(вчорашній діапазон) за трендом, вихід на наступному відкритті
  connors   — Ларрі Коннорс: RSI(2) < 10 над SMA200 → лонг, вихід при close > SMA5 (дзеркально шорт)
  xsmom     — крос-секційний моментум: щотижня лонг 3 найсильніших / шорт 3 найслабших за 30 днів
  trend     — нинішній бот (пробій, ризик 2%) для порівняння і кореляції
Комісії Bybit taker 0.055% + прослизання 0.05% на кожну сторону, фандинг 0.03%/добу.
Набори: DEV (BTC/ETH/SOL 2018–22), HOLD (8 інших монет 2018–26), RECENT (усі 11, 2023–26).
python research_alpha.py"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import load_csv, run_backtest
from bot import PARAMS

ALL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT",
       "LINKUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]
SETS = {"DEV": (ALL[:3], "2018-01-01", "2023-01-01"),
        "HOLD": (ALL[3:], "2018-01-01", "2026-12-06"),
        "RECENT": (ALL, "2023-01-01", "2026-12-06")}
COST = 0.00055 + 0.0005
FUND = 0.0003
D = {s: load_csv(f"data/{s}_1d.csv", start="2016-06-01") for s in ALL}


def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def williams(df, k=0.5, trend=50):
    o, h, l, c = df.open, df.high, df.low, df.close
    rng = (h - l).shift(1)
    up = (c > c.ewm(span=trend, adjust=False).mean()).shift(1).fillna(False).astype(bool)
    lo_px, sh_px = o + k * rng, o - k * rng
    nxt = o.shift(-1)
    r = pd.Series(0.0, index=df.index)
    long_hit = up & (h >= lo_px)
    short_hit = ~up & (l <= sh_px)
    r[long_hit] = (nxt / np.maximum(lo_px, o) - 1)[long_hit] - 2 * COST - FUND
    r[short_hit] = (1 - nxt / np.minimum(sh_px, o))[short_hit] - 2 * COST - FUND
    return r.fillna(0)


def connors(df):
    c = df.close
    sma200, sma5, r2 = c.rolling(200).mean(), c.rolling(5).mean(), rsi(c, 2)
    pos = np.zeros(len(c))
    for i in range(200, len(c)):
        p = pos[i - 1]
        if p == 0:
            if c.iloc[i] > sma200.iloc[i] and r2.iloc[i] < 10:
                p = 1
            elif c.iloc[i] < sma200.iloc[i] and r2.iloc[i] > 90:
                p = -1
        elif p == 1 and c.iloc[i] > sma5.iloc[i]:
            p = 0
        elif p == -1 and c.iloc[i] < sma5.iloc[i]:
            p = 0
        pos[i] = p
    pos = pd.Series(pos, index=c.index)
    held = pos.shift(1).fillna(0)        # рішення по закриттю, позиція з наступної свічки
    return held * c.pct_change().fillna(0) - pos.diff().abs().fillna(0) * COST - held.abs() * FUND


def trend(df):
    return run_backtest(df, PARAMS).equity.pct_change().fillna(0)


def xsmom(syms, top=3, look=30):
    closes = pd.DataFrame({s: D[s].close for s in syms})
    ret = closes.pct_change()
    mom = closes / closes.shift(look) - 1
    w = pd.DataFrame(0.0, index=closes.index, columns=syms)
    last = None
    for t in closes.index:
        if t.weekday() == 0:        # ребаланс щопонеділка
            m = mom.loc[t].dropna()
            if len(m) >= 2 * top:
                last = pd.Series(0.0, index=syms)
                last[m.nlargest(top).index] = 0.5 / top
                last[m.nsmallest(top).index] = -0.5 / top
        if last is not None:
            w.loc[t] = last
    held = w.shift(1).fillna(0)
    return (held * ret.fillna(0)).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST - held.abs().sum(axis=1) * FUND


def stats(r):
    r = r[r.index >= r.ne(0).idxmax()] if r.ne(0).any() else r
    sh = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0
    eq = (1 + r).cumprod()
    return sh, (eq.iloc[-1] ** (365 / max(len(r), 1)) - 1) * 100, (eq / eq.cummax() - 1).min() * 100


if __name__ == "__main__":
    streams = {}
    for k, (syms, a, b) in SETS.items():
        per = {"trend": [], "williams": [], "connors": []}
        for s in syms:
            df = D[s]
            for name, f in (("trend", trend), ("williams", williams), ("connors", connors)):
                per[name].append(f(df))
        out = {n: pd.concat(v, axis=1).fillna(0).mean(axis=1) for n, v in per.items()}
        if len(syms) >= 6:
            out["xsmom"] = xsmom(syms)
        out = {n: r[(r.index >= a) & (r.index < b)] for n, r in out.items()}
        streams[k] = out
        print(f"\n=== {k}: {len(syms)} монет, {a[:4]}–{b[:4]} ===")
        for n, r in out.items():
            sh, cagr, dd = stats(r)
            corr = r.corr(out["trend"]) if n != "trend" else 1.0
            print(f"  {n:9s} Sharpe {sh:5.2f}  річних {cagr:7.1f}%  просадка {dd:6.1f}%  кореляція з ботом {corr:+.2f}")
    import pickle
    pickle.dump(streams, open("/tmp/claude-0/s/789596385157/scratchpad/streams.pkl", "wb"))
