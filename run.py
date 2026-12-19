"""Development sample 1973-2019: sweep lookbacks and costs, bootstrap, figures.
The holdout (2020 on) is not touched here. See holdout.py."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trend as t

OUT = t.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
HEADLINE_BP = 2
DECADES = [("1973-79", "1973", "1979"), ("1980s", "1980", "1989"), ("1990s", "1990", "1999"),
           ("2000s", "2000", "2009"), ("2010s", "2010", "2019")]

prices = t.load_prices()
ret = t.daily_returns(prices).loc[:"2019-12-31"]

info = {"downloaded_on": (t.RAW / "downloaded_on.txt").read_text().strip(), "series": {}}
for c in prices.columns:
    s = prices[c].dropna()
    info["series"][c] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date()), "days": int(len(s))}
info["panel_last_day"] = str(prices.index[-1].date())
(OUT / "data_info.json").write_text(json.dumps(info, indent=1))

rows, curve, dec_rows = [], [], []
for L in t.LOOKBACKS:
    w = t.weights(ret, L)
    w_flat = t.weights(ret, L, vol_target=False)
    gross, turn = t.strategy_returns(w, ret, 0)
    flat_gross, _ = t.strategy_returns(w_flat, ret, 0)
    sel = slice("1973-01-01", "2019-12-31")
    g, tu = gross.loc[sel], turn.loc[sel]
    net = g - tu * HEADLINE_BP / 1e4
    row = {"lookback_days": L, "gross_sharpe": t.sharpe(g),
           "gross_sharpe_no_vol_target": t.sharpe(flat_gross.loc[sel]),
           "ann_vol": g.std() * np.sqrt(t.DAYS),
           "turnover_per_year": tu.mean() * t.DAYS,
           "breakeven_cost_bp": g.mean() / tu.mean() * 1e4,
           "net_sharpe_2bp": t.sharpe(net)}
    row["net_ci_lo"], row["net_ci_hi"] = t.ci(net)
    row["gross_ci_lo"], row["gross_ci_hi"] = t.ci(g)
    rows.append(row)
    for c in t.COSTS_BP:
        curve.append({"lookback_days": L, "cost_bp": c, "net_sharpe": t.sharpe(g - tu * c / 1e4)})
    for name, a, b in DECADES:
        gd, td = g.loc[a:b], tu.loc[a:b]
        nd = gd - td * HEADLINE_BP / 1e4
        lo, hi = t.ci(nd)
        dec_rows.append({"lookback_days": L, "decade": name, "gross_sharpe": t.sharpe(gd),
                         "net_sharpe_2bp": t.sharpe(nd), "net_ci_lo": lo, "net_ci_hi": hi,
                         "turnover_per_year": td.mean() * t.DAYS,
                         "breakeven_cost_bp": gd.mean() / td.mean() * 1e4})

summary = pd.DataFrame(rows)
curve = pd.DataFrame(curve)
dec = pd.DataFrame(dec_rows)
summary.round(3).to_csv(OUT / "dev_summary.csv", index=False)
curve.round(3).to_csv(OUT / "cost_curve.csv", index=False)
dec.round(3).to_csv(OUT / "by_decade.csv", index=False)

best = summary.loc[summary["net_sharpe_2bp"].idxmax()]
choice = {"chosen_lookback_days": int(best["lookback_days"]),
          "rule": "highest net Sharpe at 2 bp, 1973-2019", "cost_bp": HEADLINE_BP}
(OUT / "dev_choice.json").write_text(json.dumps(choice, indent=1))

# same 21-day test on the six markets that exist for the whole sample (no energy, no euro)
six = ["JPY", "GBP", "CAD", "CHF", "AUD", "USEquity"]
w6 = t.weights(ret[six], 21)
g6, tu6 = t.strategy_returns(w6, ret[six], HEADLINE_BP)
six_rows = [{"decade": name, "net_sharpe_2bp": t.sharpe(g6.loc[a:b])} for name, a, b in DECADES]
pd.DataFrame(six_rows).round(3).to_csv(OUT / "six_markets_21d.csv", index=False)

# figure 1: net Sharpe by decade
fig, ax = plt.subplots(figsize=(7, 4))
width = 0.2
for i, L in enumerate(t.LOOKBACKS):
    d = dec[dec.lookback_days == L].reset_index(drop=True)
    x = np.arange(len(d)) + (i - 1.5) * width
    err = [d.net_sharpe_2bp - d.net_ci_lo, d.net_ci_hi - d.net_sharpe_2bp]
    ax.bar(x, d.net_sharpe_2bp, width, yerr=err, capsize=2, label=f"{L} days")
ax.set_xticks(range(len(DECADES)))
ax.set_xticklabels([d[0] for d in DECADES])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("Decade")
ax.set_ylabel("Net Sharpe ratio (annualised)")
ax.set_title("Net Sharpe at 2 bp cost, by decade (bars: 95% block bootstrap)")
ax.legend(title="Lookback")
fig.tight_layout()
fig.savefig(OUT / "fig_decades.png", dpi=130, facecolor="white")

# figure 2: Sharpe against cost
fig, ax = plt.subplots(figsize=(7, 4))
for L in t.LOOKBACKS:
    d = curve[curve.lookback_days == L]
    ax.plot(d.cost_bp, d.net_sharpe, marker="o", label=f"{L} days")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("One-way trading cost (basis points of traded notional)")
ax.set_ylabel("Net Sharpe ratio (annualised)")
ax.set_title("Net Sharpe against cost, 1973-2019")
ax.legend(title="Lookback")
fig.tight_layout()
fig.savefig(OUT / "fig_cost_curve.png", dpi=130, facecolor="white")

print(summary.round(2).to_string(index=False))
print(dec.round(2).to_string(index=False))
