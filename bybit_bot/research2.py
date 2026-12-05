"""Раунд 3: заздалегідь зафіксовані кандидати, оцінка на
  DEV  = 2018–2022 на BTC/ETH/SOL (де підбирались параметри)
  HOLD = 2018–2026 на XRP/DOGE/ADA/LTC (ці монети ніколи не використовувались для підбору)
Приймається лише те, що покращує Sharpe в ОБОХ наборах.

python research2.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import FUNDING_PER_8H, SLIPPAGE, TAKER_FEE, load_csv, run_backtest
from strategy import Params

DEV = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
HOLD = ["XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]
BASE = Params(entry_len=30, exit_len=20, trend_len=50, stop_atr=3.0, risk_per_trade=0.02)
DATA = {s: load_csv(f"data/{s}_1d.csv", start="2016-06-01") for s in DEV + HOLD}


def breakout_returns(sym: str, p: Params) -> pd.Series:
    return run_backtest(DATA[sym], p).equity.pct_change()


def tsmom_returns(sym: str, lookbacks=(30, 90, 180), target_vol=0.20, rebal_band=0.25,
                  long_only=False) -> pd.Series:
    """Time-series momentum: напрям = середній знак доходу за кілька горизонтів,
    розмір = цільова волатильність / реалізована. Ребаланс лише коли ціль
    відхилилась більше ніж на rebal_band (економія комісій)."""
    df = DATA[sym]
    c = df["close"]
    r = c.pct_change()
    vol = r.ewm(span=30, min_periods=30).std() * np.sqrt(365)
    sig = sum(np.sign(c / c.shift(n) - 1) for n in lookbacks) / len(lookbacks)
    if long_only:
        sig = sig.clip(lower=0)
    target = (sig * target_vol / vol).clip(-2, 2).fillna(0)  # частка капіталу (плече ≤2)
    pos = np.zeros(len(df))
    cur = 0.0
    for i, tgt in enumerate(target.to_numpy()):
        if abs(tgt - cur) > rebal_band * max(abs(cur), 0.25):
            cur = tgt
        pos[i] = cur
    pos = pd.Series(pos, index=df.index).shift(1).fillna(0)  # рішення по закриттю, діє з наступного дня
    turnover = pos.diff().abs().fillna(0)
    cost = turnover * (TAKER_FEE + SLIPPAGE) + pos.abs() * FUNDING_PER_8H * 3
    return pos * r.fillna(0) - cost


def stats(r: pd.Series) -> tuple[float, float, float]:
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 365
    cagr = eq.iloc[-1] ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    sh = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0
    return round(cagr * 100, 1), round(dd * 100, 1), round(sh, 2)


def portfolio(series: dict[str, pd.Series], start, end) -> pd.Series:
    df = pd.DataFrame(series)[start:end]
    return df.mean(axis=1, skipna=True)


def evaluate(name, fn):
    out = []
    for label, syms, a, b in [("DEV 2018-22", DEV, "2018", "2022"), ("HOLD 2018-26", HOLD, "2018", "2026")]:
        s = portfolio({x: fn(x) for x in syms}, a, b)
        out.append((label, stats(s), s))
    print(f"{name:34s}" + "  |  ".join(f"{l}: CAGR {c:5.1f}% DD {d:6.1f}% Sh {sh:4.2f}" for l, (c, d, sh), _ in out))
    return out


def main():
    res = {}
    res["base"] = evaluate("0. Поточна (пробій)", lambda s: breakout_returns(s, BASE))
    res["long"] = evaluate("3. Пробій, лише лонги",
                           lambda s: breakout_returns(s, Params(**{**BASE.to_dict(), "allow_short": False})))
    res["ts"] = evaluate("1a. TSMOM окремо", tsmom_returns)
    res["ts_long"] = evaluate("1b. TSMOM лише лонги", lambda s: tsmom_returns(s, long_only=True))

    # 1c. комбінація 50/50 пробій + TSMOM (масштабуємо TSMOM до тієї ж волатильності)
    def combo(s):
        b, t = breakout_returns(s, BASE), tsmom_returns(s)
        k = b["2018":"2022"].std() / t["2018":"2022"].std() if s in DEV else b.std() / t.std()
        return 0.5 * b + 0.5 * t * k
    res["combo"] = evaluate("1c. 50/50 пробій + TSMOM", combo)

    # 2. масштабування ризику пробою під волатильність ринку: ризик x (медіанна vol / поточна vol)
    #   реалізуємо як зміну risk_per_trade неможливо без зміни рушія, тому перевіряємо через
    #   кореляцію: чи прибутковіші угоди в спокійні періоди?
    for s in DEV:
        r = run_backtest(DATA[s], BASE)
        vol = DATA[s]["close"].pct_change().rolling(30).std()
        tr = pd.DataFrame([(t.entry_time, t.pnl) for t in r.trades], columns=["t", "pnl"]).set_index("t")
        tr["vol"] = vol.reindex(tr.index)
        q = tr["vol"].rank(pct=True)
        print(f"   {s}: PnL угод у спокійні періоди {tr.pnl[q < .5].sum():8.1f} | у волатильні {tr.pnl[q >= .5].sum():8.1f}")

    corr = pd.concat([res["base"][0][2], res["ts"][0][2]], axis=1).corr().iloc[0, 1]
    print(f"\nКореляція пробій vs TSMOM (DEV): {corr:.2f}")


if __name__ == "__main__":
    main()
