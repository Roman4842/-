"""Годинні свічки з публічного API Coinbase Exchange (без ключів), для перевірки стопів усередині дня.
python fetch_intraday.py [днів=730]"""
import sys
import time

import pandas as pd
import requests

PAIRS = {"BTCUSDT": "BTC-USD", "ETHUSDT": "ETH-USD", "SOLUSDT": "SOL-USD"}
URL = "https://api.exchange.coinbase.com/products/{}/candles"


def fetch(product: str, days: int, s: requests.Session) -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=days)
    rows, t = [], start
    while t < end:
        t2 = min(t + pd.Timedelta(hours=300), end)
        for attempt in range(5):
            r = s.get(URL.format(product), params={"granularity": 3600, "start": t.isoformat(), "end": t2.isoformat()},
                      headers={"User-Agent": "research-script"}, timeout=20)
            if r.status_code == 429:
                time.sleep(2 ** attempt); continue
            r.raise_for_status(); break
        rows += r.json()
        t = t2
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["time"], unit="s")
    return df.drop(columns="time").drop_duplicates("timestamp").sort_values("timestamp")[
        ["timestamp", "open", "high", "low", "close", "volume"]]


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 730
    s = requests.Session()
    for sym, prod in PAIRS.items():
        df = fetch(prod, days, s)
        df.to_csv(f"data/intraday/{sym}_1h.csv", index=False)
        print(sym, len(df), df.timestamp.min(), "→", df.timestamp.max())
