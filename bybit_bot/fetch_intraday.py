"""Годинні свічки з публічного API Coinbase Exchange (без ключів), для перевірки стопів усередині дня.
python fetch_intraday.py [днів=730] [монети через кому] [секунд у свічці=3600]"""
import sys
import time

import pandas as pd
import requests

PAIRS = {"BTCUSDT": "BTC-USD", "ETHUSDT": "ETH-USD", "SOLUSDT": "SOL-USD", "XRPUSDT": "XRP-USD",
         "DOGEUSDT": "DOGE-USD", "ADAUSDT": "ADA-USD", "LTCUSDT": "LTC-USD", "LINKUSDT": "LINK-USD",
         "AVAXUSDT": "AVAX-USD", "DOTUSDT": "DOT-USD", "BCHUSDT": "BCH-USD"}
URL = "https://api.exchange.coinbase.com/products/{}/candles"


def fetch(product: str, days: int, s: requests.Session, gran: int = 3600) -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=days)
    rows, t = [], start
    while t < end:
        t2 = min(t + pd.Timedelta(seconds=300 * gran), end)
        for attempt in range(5):
            r = s.get(URL.format(product), params={"granularity": gran, "start": t.isoformat(), "end": t2.isoformat()},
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
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(PAIRS)
    s = requests.Session()
    for sym, prod in ((k, v) for k, v in PAIRS.items() if k in only):
        gran = int(sys.argv[3]) if len(sys.argv) > 3 else 3600
        df = fetch(prod, days, s, gran)
        df.to_csv(f"data/intraday/{sym}_{'1h' if gran == 3600 else str(gran // 60) + 'm'}.csv", index=False)
        print(sym, len(df), df.timestamp.min(), "→", df.timestamp.max())
