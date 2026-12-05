"""Самонавчання годинного режиму volume: раз на місяць бот перебирає 81 варіант налаштувань
(канал, поріг обсягу, фільтр імпульсу) на останніх N місяцях годинних свічок і бере той,
що дав найбільшу суму R (мінімум 10 угод). Лише минулі дані — без заглядання вперед.
Обґрунтування: research_adaptive.py (walk-forward 2024–26)."""
import itertools

import pandas as pd

import intraday as it

GRID = list(itertools.product((72, 96, 120), (2.5, 3.0, 4.0), (0.0, 1.39, 2.05), (0.0, 0.53, 1.02)))
MIN_TRADES = 10


def history(client, sym: str, hours: int) -> pd.DataFrame:
    if hasattr(client, "klines_history"):
        return client.klines_history(sym, "60", hours)
    return client.klines(sym, "60", limit=hours)


def choose(frames: dict, months: int = 12, be_r: float = 1.0, stop_atr: float = 2.0, max_bars: int = 120):
    """frames: {монета: годинні свічки}. Повертає (n, vol_mult, min_body, min_brk), сума R, угод — або None."""
    best = None
    for g in GRID:
        n, vm, body, brk = g
        tot, cnt = 0.0, 0
        for df in frames.values():
            if len(df) < 24 * 60:
                continue
            start = df.index[-1] - pd.DateOffset(months=months)
            _, t = it.backtest(df, it.strat_breakout(df, n=n, stop_atr=stop_atr, max_bars=max_bars, vol_mult=vm,
                                                     min_body=body, min_brk=brk), start=start, be_r=be_r)
            tot += t.R.sum() if len(t) else 0.0
            cnt += len(t)
        if cnt >= MIN_TRADES and (best is None or tot > best[1]):
            best = (g, tot, cnt)
    return best
