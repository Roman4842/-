"""Режим «завжди в ринку»: щодня бот у лонгу або шорті (без очікування сигналів).
Напрям = швидка EMA vs повільна EMA (always-in trend). Розмір = плече L від капіталу.
Витрати: комісія taker+прослизання при кожному розвороті, фандинг щодня, ліквідація
по внутрішньоденному максимуму/мінімуму (підтримувальна маржа 0.5%).
Протокол: DEV = BTC/ETH/SOL 2018–22, HOLD = 7 інших монет, RECENT = 2023–26.
python research_constant.py
"""
import numpy as np
import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE, load_csv

DEV = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
HOLD = ["XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]
DATA = {s: load_csv(f"data/{s}_1d.csv", start="2017-01-01", end="2026-12-05") for s in DEV + HOLD}
COST = TAKER_FEE + SLIPPAGE
MMR = 0.005


def always_in(df, fast, slow, lev, long_only=False):
    c = df["close"]
    pos = np.sign(c.ewm(span=fast).mean() - c.ewm(span=slow).mean())
    if long_only:
        pos = pos.clip(lower=0)
    pos = pos.shift(1).fillna(0) * lev  # рішення по закриттю, діє з наступного дня
    r = c.pct_change().fillna(0)
    # найгірший рух всередині дня проти позиції (для ліквідації)
    adverse = np.where(pos > 0, df["low"] / c.shift(1) - 1, df["high"] / c.shift(1) - 1)
    worst = pos * pd.Series(adverse, index=df.index).fillna(0)
    ret = pos * r - pos.diff().abs().fillna(0) * COST - pos.abs() * FUNDING_PER_8H * 3
    liq = worst <= -(1 - MMR * pos.abs())  # капітал у найгіршій точці < підтримувальної маржі
    return ret.where(~liq, -1.0), liq


def equity(ret):
    eq = (1 + ret.clip(lower=-1)).cumprod()
    return eq


def stats(rets: pd.DataFrame):
    r = rets.mean(axis=1, skipna=True).dropna()
    eq = equity(r)
    yrs = len(r) / 365
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1
    sh = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0
    return round(cagr * 100, 1), round(((eq / eq.cummax()) - 1).min() * 100, 1), round(sh, 2)


def main():
    print("1) Пошук правила «завжди в ринку» при плечі 1x (Sharpe по наборах)")
    best = []
    for fast, slow in [(5, 20), (10, 30), (10, 50), (20, 100), (3, 10)]:
        for lo in (False, True):
            res = []
            for syms, a, b in [(DEV, "2018", "2022"), (HOLD, "2018", "2026"), (DEV, "2023", "2026")]:
                rets = pd.DataFrame({s: always_in(DATA[s], fast, slow, 1.0, lo)[0] for s in syms})[a:b]
                res.append(stats(rets))
            tag = f"EMA {fast}/{slow}{' лише лонг' if lo else ''}"
            best.append((min(x[2] for x in res), tag, fast, slow, lo, res))
            print(f"  {tag:22s} " + " | ".join(f"{c:6.1f}%/рік DD {d:6.1f}% Sh {s:5.2f}" for c, d, s in res))
    best.sort(reverse=True)
    _, tag, fast, slow, lo, _ = best[0]
    print(f"\nНайстійкіше (найкращий мінімальний Sharpe по трьох наборах): {tag}")

    print("\n2) «$1000 → $2000 за тиждень»: усі тижні 2023–2026, BTC/ETH/SOL порівну, правило вище")
    print(f"  {'плече':>6} | {'типовий тиждень':>15} | {'x2 за тиждень':>13} | {'-50% за тиждень':>15} | {'ліквідація за тиждень':>21} | {'$1000 за 4 роки →':>18}")
    for lev in [1, 3, 5, 10, 20, 50, 100]:
        rets = pd.DataFrame({s: always_in(DATA[s], fast, slow, lev, lo)[0] for s in DEV})["2023":"2026"]
        liqs = pd.DataFrame({s: always_in(DATA[s], fast, slow, lev, lo)[1] for s in DEV})["2023":"2026"]
        r = rets.mean(axis=1)
        wk = (1 + r.clip(lower=-1)).resample("W").prod() - 1
        wliq = liqs.any(axis=1).resample("W").max()
        eq = equity(r)
        print(f"  {lev:5d}x | {wk.median()*100:14.1f}% | {(wk >= 1).mean()*100:12.2f}% | {(wk <= -.5).mean()*100:14.1f}% | "
              f"{wliq.mean()*100:20.1f}% | {('$%s' % format(eq.iloc[-1]*1000, ',.0f')) if eq.min() > 0.001 else 'рахунок згорів':>18}")


if __name__ == "__main__":
    main()
