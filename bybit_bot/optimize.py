"""Walk-forward перевірка: підбір параметрів лише на минулому (in-sample),
оцінка на «невидимому» майбутньому (out-of-sample).

Критерій вибору — середній Sharpe по ВСІХ монетах одночасно, а не по одній:
параметри, які працюють лише на одному активі, — це підгонка під шум.

Запуск:  python optimize.py [--split 2023-01-01]
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from backtest import load_csv, run_backtest
from strategy import Params

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
GRID = {
    "entry_len": [20, 30, 55],
    "exit_len": [10, 20],
    "trend_len": [50, 100, 200],
    "stop_atr": [2.0, 3.0, 4.0],
}


def score(params: Params, start: str, end: str | None) -> tuple[float, list[dict]]:
    ms = []
    for s in SYMBOLS:
        df = load_csv(f"data/{s}_1d.csv")
        # беремо запас історії для прогріву індикаторів, але рахуємо з start
        warm = df[df.index < start].tail(250)
        part = df[(df.index >= start) & ((df.index < end) if end else True)]
        r = run_backtest(pd.concat([warm, part]), params)
        eq = r.equity[r.equity.index >= start]
        from backtest import Result
        m = Result(eq, [t for t in r.trades if t.entry_time >= pd.Timestamp(start)]).metrics()
        m["symbol"] = s
        ms.append(m)
    return float(np.mean([m["sharpe"] for m in ms])), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--is-start", default="2018-01-01")
    ap.add_argument("--split", default="2023-01-01")
    args = ap.parse_args()

    rows = []
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        kw = dict(zip(keys, combo))
        if kw["exit_len"] >= kw["entry_len"]:
            continue
        p = Params(**kw)
        sh, _ = score(p, args.is_start, args.split)
        rows.append({**kw, "is_sharpe": round(sh, 3)})
    res = pd.DataFrame(rows).sort_values("is_sharpe", ascending=False)
    print("ТОП-10 параметрів in-sample", args.is_start, "->", args.split)
    print(res.head(10).to_string(index=False))

    best = Params(**{k: res.iloc[0][k] for k in keys})
    best.entry_len, best.exit_len, best.trend_len = int(best.entry_len), int(best.exit_len), int(best.trend_len)
    print("\nНайкращі:", best)
    for label, (a, b) in {"IN-SAMPLE": (args.is_start, args.split), "OUT-OF-SAMPLE": (args.split, None)}.items():
        sh, ms = score(best, a, b)
        print(f"\n{label}  середній Sharpe={sh:.2f}")
        for m in ms:
            print("  ", m)

    print("\nМедіана Sharpe по всій сітці (стійкість):", round(res.is_sharpe.median(), 2),
          "| частка комбінацій з Sharpe>0:", round((res.is_sharpe > 0).mean(), 2))


if __name__ == "__main__":
    main()
