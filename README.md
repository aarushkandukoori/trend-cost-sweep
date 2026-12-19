# Trend following after costs

**Question.** A momentum strategy trades up to 10 markets at 10% volatility. How much edge is left after costs, by decade and lookback?

**Data.** Daily to 2026-10-30 (fetched 2026-12-19): five dollar exchange rates from 1971 and the euro from 1999 (Federal Reserve H.10, via FRED), WTI, Brent and Henry Hub spot prices from 1986-97 (EIA, via FRED), and the US stock excess return from 1971 (Ken French's data library). Fed and EIA data are US government data; French forbids redistribution, so `download.py` fetches everything.

**Method.**
- Long a market if it rose over the last 21, 63, 126 or 252 trading days, short if it fell.
- Size markets to equal risk, average, scale the portfolio to 10% (realised 10.7%).
- Flat cost per unit traded, 0 to 20 bp; headline 2 bp.
- Circular block bootstrap, 20-day blocks, 2000 resamples.
- Day t uses returns up to day t-1 only (tested).
- 1973-2019 is development; the best net lookback at 2 bp was picked there (21 days). 2020 on was run once, after.

**Result.** Sharpe ratios, with 95% intervals:

| Lookback (days) | Gross | Net at 2 bp | Turnover per year | Breakeven cost (bp) |
|---|---|---|---|---|
| 21 | 0.90 | 0.69 [0.35, 1.05] | 111 | 8.7 |
| 63 | 0.71 | 0.58 [0.27, 0.90] | 70 | 10.8 |
| 126 | 0.54 | 0.44 [0.11, 0.78] | 53 | 11.0 |
| 252 | 0.69 | 0.62 [0.31, 0.94] | 39 | 19.1 |
| 21, holdout 2020-26 | 0.25 | 0.06 [-0.66, 0.74] | 101 | 2.6 |

![](results/fig_decades.png)
![](results/fig_cost_curve.png)

For 21 days the net Sharpe falls from 1.43 in the 1980s to 0.17 and 0.12 in the 2000s and 2010s, with intervals that include zero. Only six markets exist before 1986; on those six alone the fall is the same (1.45, 0.49, 0.04, 0.00 for the 1980s to 2010s). In the holdout, 2 bp cuts 0.25 to 0.06.

**What could be wrong.**
- Spot prices, not futures: no carry, roll or financing.
- Few markets; one flat cost for every market and era.
- Noon FX and close-based stock and oil prices are not simultaneous; WTI on 2020-04-20 (negative) gets a zero return.
- The lookback was picked on the data that ranks it; the holdout is short.

**Run.**
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python download.py && .venv/bin/python run.py && .venv/bin/python holdout.py
.venv/bin/python -m pytest
```
About two minutes. Numbers are in `results/`.
