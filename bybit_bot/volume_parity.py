"""Справжній бот у режимі volume (годинні свічки) на симуляторі з правилами Bybit проти бектесту intraday.py.
python volume_parity.py [символ] [старт]"""
import logging
import sys

import pandas as pd

import bot as botmod
import intraday as it
from bot import Bot, PARAMS
from grow_max import SPECS
from sim import BybitSim
from strategy import Params

sym = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
start = sys.argv[2] if len(sys.argv) > 2 else "2025-06-01"
logging.getLogger("bot").setLevel(logging.CRITICAL)
botmod.MAX_DRAWDOWN = 0.99
h = it.load_h(sym)
data = {sym: h[h.index >= pd.Timestamp(start) - pd.Timedelta(days=80)]}
ex = BybitSim(data, 1000.0, specs=SPECS, bar_hours=1.0, maker_fill=0)
p = Params(**{**PARAMS.to_dict(), "risk_per_trade": 0.01, "max_leverage": 5})
b = Bot(ex, symbols=[sym], params=p, dry_run=False, state_file=None, use_limit=False, mode="volume")
for t in data[sym].index:
    ex.advance(t)
    if t >= pd.Timestamp(start):
        b.step()
e, tr = it.backtest(h, it.strat_breakout(h, n=96, max_bars=120, vol_mult=3.0), start=start)
bt = [(x.entry.floor("h"), x.side) for x in tr.itertuples()]
bo = [(x.entry_time, x.side) for x in ex.trades]
print(f"{sym} з {start}: угод бектест {len(bt)}, бот {len(bo)}, спільних входів {len(set(bt) & set(bo))}")
print(f"  капітал бектест {e.iloc[-1]:.1f}, бот {list(ex.equity_curve.values())[-1]:.1f}")
print("  лише в бектесті:", sorted(set(bt) - set(bo))[:5], " лише в боті:", sorted(set(bo) - set(bt))[:5])
