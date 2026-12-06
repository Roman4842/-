"""Монте-Карло: які дохід і просадку реально очікувати за рік.

Перемішуємо історичні денні доходи портфеля блоками по 30 днів (щоб
зберегти серії) і будуємо 5000 альтернативних «років».
python montecarlo.py
"""
import numpy as np
import pandas as pd

from backtest import load_csv
from bot import PARAMS, SYMBOLS
from portfolio import Sleeve, run_multi


def main(n_paths=5000, horizon=365, block=30, seed=7):
    data = {s: load_csv(f"data/{s}_1d.csv", start="2017-01-01") for s in SYMBOLS}
    r = run_multi(data, [Sleeve(s, PARAMS) for s in SYMBOLS], start="2018-01-01").equity.pct_change().dropna().to_numpy()
    rng = np.random.default_rng(seed)
    rets, dds = [], []
    for _ in range(n_paths):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, len(r) - block, horizon // block + 1)])[:horizon]
        eq = np.cumprod(1 + r[idx])
        rets.append(eq[-1] - 1)
        dds.append((eq / np.maximum.accumulate(eq) - 1).min())
    rets, dds = np.array(rets) * 100, np.array(dds) * 100
    q = lambda a, p: round(float(np.percentile(a, p)), 1)
    print(f"Дохід за рік:  поганий (5%) {q(rets,5)}%  | типовий {q(rets,50)}%  | добрий (95%) {q(rets,95)}%")
    print(f"Ймовірність збиткового року: {round(float((rets < 0).mean()) * 100, 1)}%")
    print(f"Макс. просадка за рік: типова {q(dds,50)}%  | погана (5%) {q(dds,5)}%  | найгірша {round(float(dds.min()),1)}%")


if __name__ == "__main__":
    main()
