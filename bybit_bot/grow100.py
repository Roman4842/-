"""Розгін $100: справжній код бота на симуляторі Bybit з реальними мінімумами ордерів.
python grow100.py
"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from backtest import load_csv
from bot import PARAMS
from sim import SimExchange
from bot import Bot
from strategy import Params

# реальні параметри інструментів Bybit (USDT-перпетуали)
SPECS = {
    "BTCUSDT": {"qty_step": "0.001", "min_qty": 0.001, "tick": "0.1", "min_notional": 5.0},
    "ETHUSDT": {"qty_step": "0.01", "min_qty": 0.01, "tick": "0.01", "min_notional": 5.0},
    "SOLUSDT": {"qty_step": "0.1", "min_qty": 0.1, "tick": "0.01", "min_notional": 5.0},
}
# (ризик, плече, аварійна зупинка) — як у профілях bot.py
PROFILES = {"safe 2%": (0.02, 2, 0.25), "moderate 5%": (0.05, 5, 0.35), "aggressive 10%": (0.10, 10, 0.50),
            "max 20%": (0.20, 10, 0.75), "30%": (0.30, 10, 0.95), "50%": (0.50, 10, 0.95)}
SETS = {"BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "ETH+SOL": ["ETHUSDT", "SOLUSDT"]}
STARTS = ["2020-07-01", "2023-01-01", "2025-01-01"]


def run(args):
    start, setname, prof = args
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    syms = SETS[setname]
    risk, lev, halt = PROFILES[prof]
    import bot as botmod
    botmod.MAX_DRAWDOWN = halt
    p = Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": lev})
    data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)),
                        end="2026-12-05") for s in syms}
    ex = SimExchange(data, 100.0, specs=SPECS)
    bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None)
    skipped = errors = 0
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            acts = bot.step()
            skipped += sum(a["action"] == "skip_small" for a in acts)
            errors += sum(a["action"] == "error" for a in acts)
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq = eq[eq.index >= start]
    dd = (eq / eq.cummax() - 1).min() * 100
    return start, setname, prof, eq.iloc[-1], eq.min(), dd, len(ex.trades), skipped, ex.liquidated, errors


if __name__ == "__main__":
    jobs = [(st, s, p) for st in STARTS for s in SETS for p in PROFILES]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, jobs))
    for st in STARTS:
        print(f"\n=== Старт $100 з {st} до 04.12.2026 ===")
        for r in [x for x in res if x[0] == st]:
            _, s, p, fin, mn, dd, n, sk, liq, er = r
            print(f"  {s:12s} {p:15s} → ${fin:9,.2f} {'ЛІКВІДАЦІЯ' if liq else '':10s} мін. ${mn:7.2f}  просадка {dd:5.0f}%  угод {n:3d}  пропущено {sk:3d}  помилок {er}")
