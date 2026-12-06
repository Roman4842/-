"""Модель точних входів (мета-розмітка, López de Prado): стратегія дає сигнал,
модель машинного навчання оцінює ймовірність, що угода буде плюсовою.
Чесна перевірка walk-forward: прогноз на рік Y навчений ЛИШЕ на угодах, закритих до Y.
python meta_model.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import load_csv, run_backtest
from bot import PARAMS
from strategy import add_indicators, ema

ALL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT",
       "LINKUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]


def features(sym_d: pd.DataFrame, btc: pd.DataFrame, fng: pd.Series, t_sig, side: int) -> dict:
    d = sym_d.loc[:t_sig]
    r = d.iloc[-1]
    c = d["close"]
    b = btc.loc[:t_sig]
    bc = b["close"]
    lvl = r["hi_entry"] if side > 0 else r["lo_entry"]
    f = {
        "side": side,
        "atr_pct": r["atr"] / r["close"],
        "atr_ratio": r["atr"] / r["atr_ref"] if r["atr_ref"] > 0 else 1.0,
        "dist_ema": side * (r["close"] - r["ema"]) / r["atr"],
        "brk": side * (r["close"] - lvl) / r["atr"],
        "body": side * (r["close"] - r["open"]) / r["atr"],
        "mom7": side * (c.iloc[-1] / c.iloc[-8] - 1),
        "mom30": side * (c.iloc[-1] / c.iloc[-31] - 1),
        "mom90": side * (c.iloc[-1] / c.iloc[-91] - 1) if len(c) > 91 else 0.0,
        "vol_ratio": d["volume"].iloc[-1] / max(d["volume"].iloc[-31:-1].mean(), 1e-9),
        "btc_trend": side * np.sign(bc.iloc[-1] - ema(bc, 50).iloc[-1]),
        "btc_mom30": side * (bc.iloc[-1] / bc.iloc[-31] - 1),
        "fng": fng.asof(t_sig) if fng.index[0] <= t_sig else 50.0,
    }
    f["fng_side"] = side * (f["fng"] - 50)
    return f


def build_dataset() -> pd.DataFrame:
    fng = pd.read_csv("data/fear_greed.csv", parse_dates=["timestamp"]).set_index("timestamp")["value"].sort_index()
    btc = load_csv("data/BTCUSDT_1d.csv", start="2016-01-01")
    rows = []
    for s in ALL:
        df = load_csv(f"data/{s}_1d.csv", start="2016-01-01")
        d = add_indicators(df, PARAMS)
        res = run_backtest(df, PARAMS)
        for tr in res.trades:
            if tr.reason == "end" or tr.exit_time is None:
                continue
            i = d.index.get_loc(tr.entry_time)
            t_sig = d.index[i - 1]
            if t_sig < btc.index[60]:
                continue
            risk = tr.qty * PARAMS.stop_atr * d.loc[t_sig, "atr"]
            row = features(d, btc, fng, t_sig, tr.side)
            row.update(sym=s, entry=tr.entry_time, exit=tr.exit_time, R=tr.pnl / risk)
            rows.append(row)
    return pd.DataFrame(rows).sort_values("entry").reset_index(drop=True)


FEATS = ["side", "atr_pct", "atr_ratio", "dist_ema", "brk", "body", "mom7", "mom30", "mom90",
         "vol_ratio", "btc_trend", "btc_mom30", "fng", "fng_side"]
MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)),
    "boosting": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                   subsample=0.8, random_state=0),
}


def walk_forward(ds: pd.DataFrame, model: str, first_year=2020) -> pd.DataFrame:
    out = []
    for y in range(first_year, 2027):
        t0 = pd.Timestamp(f"{y}-01-01")
        tr = ds[ds["exit"] < t0]
        te = ds[(ds["entry"] >= t0) & (ds["entry"] < pd.Timestamp(f"{y+1}-01-01"))]
        if len(tr) < 100 or te.empty:
            continue
        m = MODELS[model]()
        m.fit(tr[FEATS].fillna(0), (tr["R"] > 0).astype(int))
        p_tr = m.predict_proba(tr[FEATS].fillna(0))[:, 1]
        te = te.copy()
        te["p"] = m.predict_proba(te[FEATS].fillna(0))[:, 1]
        te["cut30"] = np.quantile(p_tr, 0.3)   # поріг: відсіяти найгірші 30% за історією навчання
        out.append(te)
    return pd.concat(out)


def report(name, wf):
    auc = roc_auc_score(wf["R"] > 0, wf["p"])
    take = wf[wf["p"] >= wf["cut30"]]
    skip = wf[wf["p"] < wf["cut30"]]
    print(f"\n{name}: AUC {auc:.3f} (0.5 = вгадування)")
    for lbl, x in (("усі угоди", wf), ("модель бере", take), ("модель відсіює", skip)):
        print(f"  {lbl:15s} угод {len(x):4d}  виграшних {(x.R > 0).mean()*100:5.1f}%  "
              f"середнє R {x.R.mean():+.3f}  сума R {x.R.sum():+7.1f}")
    print("  по роках (сума R: усі → взяті):",
          ", ".join(f"{y}: {g.R.sum():+.0f}→{g[g.p >= g.cut30].R.sum():+.0f}" for y, g in wf.groupby(wf.entry.dt.year)))


if __name__ == "__main__":
    ds = build_dataset()
    print(f"Датасет: {len(ds)} угод, {ds.sym.nunique()} монет, виграшних {(ds.R > 0).mean()*100:.1f}%, "
          f"середнє R {ds.R.mean():+.3f}")
    for m in MODELS:
        report(m, walk_forward(ds, m))
