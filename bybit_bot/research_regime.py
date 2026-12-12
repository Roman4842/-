"""Скіл crypto-regime-analyzer (tradermonty) як фільтр пробоїв volume. Для кожного дня — знімок лише з
минулого: денні закриття 11 монет до вчора включно (BTC + 10 альтів), без домінації й фандингу
(у скілі їхня вага перерозподіляється). Бал 0–100; зони скілу: <40 RISK_OFF, 40–79 NEUTRAL, ≥80 RISK_ON.
python research_regime.py"""
import sys
import pandas as pd
import intraday as it
from grow_max import SPECS

sys.path.insert(0, "/home/user/-/.claude/skills/crypto-regime-analyzer/scripts")
from crypto_regime_analyzer import run_analysis  # noqa: E402

SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
D = pd.DataFrame({s: pd.read_csv(f"data/{s}_1d.csv", index_col=0, parse_dates=True)["close"] for s in SPECS}).sort_index()
D.index = D.index.tz_localize(None) if D.index.tz is not None else D.index
score = {}
for day in pd.date_range("2023-01-01", D.index[-1], freq="D"):
    past = D[D.index < day].tail(420)
    series = {("BTC" if s == "BTCUSDT" else s.replace("USDT", "")): past[s].dropna().tolist() for s in SPECS
              if past[s].notna().sum() >= 220}   # LINK лише з 2024-12 — без неї, поки історії мало
    try:
        score[day] = run_analysis({"as_of": str(day), "series": series, "dominance_series": [], "funding": {}})["composite"]["score"]
    except Exception as e:
        score[day] = None
REG = pd.Series(score, dtype=float)
REG.to_csv("data/regime_score.csv")
print("бал: ", REG.describe().round(1).to_dict())
rows = []
for s in SPECS:
    df = it.load_h(s)
    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
    _, t = it.backtest(df, sig, start="2023-01-01", be_r=1.0)
    t = t.drop_duplicates("entry").set_index("entry")
    for i, sg in sig.items():
        if i + 1 >= len(df) or df.index[i + 1] not in t.index:
            continue
        sc = REG.get(df.index[i].normalize())
        rows.append(dict(t=df.index[i], R=t.loc[df.index[i + 1], "R"], grp="SEL" if s in SEL else "HOLD",
                         side=sg.side, sc=sc))
X = pd.DataFrame(rows).dropna()
X["zone"] = pd.cut(X.sc, [-1, 40, 80, 101], labels=["RISK_OFF", "NEUTRAL", "RISK_ON"], right=False)
for name, p in {"SEL 23–24": X[(X.grp == "SEL") & (X.t < "2025")], "SEL 25–26": X[(X.grp == "SEL") & (X.t >= "2025")],
                "HOLD 23–24": X[(X.grp == "HOLD") & (X.t < "2025")], "HOLD 25–26": X[(X.grp == "HOLD") & (X.t >= "2025")]}.items():
    g = p.groupby(["side", "zone"], observed=True).R.agg(["count", "mean"])
    print(f"\n{name}: " + "  ".join(f"{'Л' if sd > 0 else 'Ш'} {z}: {int(r['count'])} / {r['mean']:+.2f}" for (sd, z), r in g.iterrows()))
