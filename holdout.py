"""Holdout 2020-01-01 to the end of the data. Run once, after run.py.
Uses only the lookback and the cost that run.py chose on 1973-2019."""
import json
import numpy as np
import trend as t

OUT = t.Path(__file__).parent / "results"
choice = json.loads((OUT / "dev_choice.json").read_text())
L, cost = choice["chosen_lookback_days"], choice["cost_bp"]

ret = t.daily_returns(t.load_prices())
w = t.weights(ret, L)
gross, turn = t.strategy_returns(w, ret, 0)
g, tu = gross.loc["2020-01-01":], turn.loc["2020-01-01":]
net = g - tu * cost / 1e4

result = {"lookback_days": L, "first_day": str(g.index[0].date()), "last_day": str(g.index[-1].date()),
          "gross_sharpe": t.sharpe(g), "net_sharpe_2bp": t.sharpe(net),
          "ann_vol": g.std() * np.sqrt(t.DAYS),
          "turnover_per_year": tu.mean() * t.DAYS,
          "breakeven_cost_bp": g.mean() / tu.mean() * 1e4,
          "net_sharpe_by_cost_bp": {str(c): t.sharpe(g - tu * c / 1e4) for c in t.COSTS_BP}}
result["net_ci_lo"], result["net_ci_hi"] = t.ci(net)
result["gross_ci_lo"], result["gross_ci_hi"] = t.ci(g)
(OUT / "holdout.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
