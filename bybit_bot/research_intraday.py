"""Частіша торгівля: та сама стратегія на 4-годинних і годинних свічках (Coinbase, 2022-12 → 2026-12).
Варіанти зафіксовані заздалегідь. DEV = 2023–24, TEST = 2025–26. python research_intraday.py"""
import pandas as pd

from backtest import load_csv, run_backtest
from bot import PARAMS
from strategy import Params

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def bars(sym, rule):
    h = pd.read_csv(f"data/intraday/{sym}_1h.csv", parse_dates=["timestamp"]).set_index("timestamp")
    if rule == "1h":
        return h
    return h.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()


def P(k=1, **kw):
    return Params(**{**PARAMS.to_dict(), "entry_len": PARAMS.entry_len * k, "exit_len": PARAMS.exit_len * k,
                     "trend_len": PARAMS.trend_len * k, "atr_len": PARAMS.atr_len * k, **kw})


VARIANTS = {   # назва: (таймфрейм, годин у свічці, параметри)
    "денні (як зараз)": ("1D", 24, P()),
    "4 год, ті самі 30/20/50 свічок": ("4h", 4, P()),
    "4 год, ×6 (той самий горизонт)": ("4h", 4, P(6)),
    "1 год, ті самі 30/20/50 свічок": ("1h", 1, P()),
    "1 год, ×4": ("1h", 1, P(4)),
}

if __name__ == "__main__":
    for per, (a, b) in {"DEV 2023–24": ("2023-01-01", "2025-01-01"), "TEST 2025–26": ("2025-01-01", "2026-12-06")}.items():
        print(f"\n=== {per}, ризик 2%, плече ≤2x, комісії taker + прослизання + фандинг ===")
        for name, (rule, bh, p) in VARIANTS.items():
            tot, trades, dds = [], 0, []
            for s in SYMS:
                if rule == "1D":
                    df = load_csv(f"data/{s}_1d.csv", start="2021-06-01")
                else:
                    df = bars(s, rule)
                warm = df[df.index < a].tail(p.trend_len * 3)
                df = pd.concat([warm, df[(df.index >= a) & (df.index < b)]])
                res = run_backtest(df, p, bar_hours=bh)
                eq = res.equity[res.equity.index >= a]
                tot.append(eq.iloc[-1] / eq.iloc[0] - 1)
                dds.append((eq / eq.cummax() - 1).min())
                trades += sum(t.entry_time >= pd.Timestamp(a) for t in res.trades)
            print(f"  {name:32s} дохід (сер. по монетах) {sum(tot)/3*100:+6.1f}%   гірша просадка {min(dds)*100:6.1f}%   "
                  f"угод {trades:4d}  ({trades / 3 / ((pd.Timestamp(b) - pd.Timestamp(a)).days / 7):.1f}/тижд. на монету)")
