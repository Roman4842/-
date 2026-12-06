"""Як рухався BTC після великих новинних подій і що робив бот. python research_events.py"""
import pandas as pd
from backtest import load_csv
from sim import replay
from bot import PARAMS
EV = {"Китай забороняє крипту": "2021-09-24", "Terra/UST втрачає прив'язку": "2022-05-09",
      "Celsius зупиняє виведення": "2022-06-12", "FTX крах": "2022-11-08",
      "SEC позов проти Binance": "2023-06-05", "злам Bybit": "2025-02-21"}
btc = load_csv("data/BTCUSDT_1d.csv", start="2016-01-01")
data = {s: load_csv(f"data/{s}_1d.csv", start="2019-01-01") for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]}
ex, _ = replay(data, PARAMS, start="2020-01-01")
c = btc.close
for name, d in EV.items():
    t = pd.Timestamp(d)
    r = {h: (c.asof(t + pd.Timedelta(days=h)) / c.asof(t) - 1) * 100 for h in (1, 3, 7, 30)}
    pos = [(tr.side, tr.entry_time.date()) for tr in ex.trades if tr.entry_time <= t <= tr.exit_time]
    print(f"{name:30s} {d}: BTC після +1д {r[1]:+5.1f}%  +3д {r[3]:+5.1f}%  +7д {r[7]:+5.1f}%  +30д {r[30]:+6.1f}%  "
          f"бот у цей день: {pos or 'без позиції'}")
