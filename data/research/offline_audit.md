# Strategy Quantitative Research Report

## reversal_breakout (breakout_test_sim_2014-01-01_to_2026-12-12_86f85b13.json) (2014-01-02 -> 2026-12-11)
- **Equity:** $426,621.45 | **After-Exit-Tax:** $417,976.89 | **CAGR:** 11.86% | **Max DD:** 40.15% | **Sharpe:** 0.586 (skew -0.235, kurt 7.70)
- **PSR vs SR=0:** 98.19% (z=+2.10)
- **PSR vs Benchmarks:** benchmark_spy_norm: 35.4% (bm SR 0.691) | benchmark_spy_after_tax: 36.6% (bm SR 0.682) | benchmark_qqq_norm: 20.1% (bm SR 0.821) | benchmark_qqq_after_tax: 22.4% (bm SR 0.799)
- **Deflated Sharpe (DSR):** N=6: 95.2% (SR* 0.12) | N=20: 92.8% (SR* 0.18) | N=50: 90.9% (SR* 0.21) | N=100: 89.5% (SR* 0.24)
- **Tail Concentration:** Top 5% (13 trades) = 125.9% of stock P&L (Ex-top-5%: $-76,143 / -5.8R) | Median trade: -0.505R ($-530)
- **Stock R-Mult Test:** t=+2.75 (1-sided p=0.00293) | 5k R-Sum Boot P5/P50/P95: +63.5R / +145.1R / +243.1R (P<=0: 0.12%)
- **20d Block Bootstrap (2000 runs):** Equity P5/P50/P95 = $108,394 / $409,760 / $1,612,467 | Max DD P50/P95 = 45.8% / 66.4% | P(Profit>0)=96.0%, P(Beat SPY)=52.9%
- **Consistency:** 9/13 positive years | Beat SPY in 5/13 years
- **Cost Stress (turnover drag):** +10bp_per_fill: $+312,447 | +20bp_per_fill: $+298,272 | +40bp_per_fill: $+269,922 | +60bp_per_fill: $+241,572

| Sub-period | Return | CAGR | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| 2014-2019 | +46.9% | +6.6% | +0.45 | 31.5% |
| 2020-2022 | +19.4% | +6.1% | +0.35 | 37.5% |
| 2023-2026 | +143.4% | +25.4% | +0.99 | 31.1% |

## fundamental_turnaround (funamentals_test_sim_2014-01-01_to_2026-12-12_04e375c3.json) (2014-01-02 -> 2026-12-11)
- **Equity:** $335,497.65 | **After-Exit-Tax:** $323,389.38 | **CAGR:** 9.81% | **Max DD:** 47.56% | **Sharpe:** 0.525 (skew -0.027, kurt 10.44)
- **PSR vs SR=0:** 97.03% (z=+1.89)
- **PSR vs Benchmarks:** benchmark_spy_norm: 27.6% (bm SR 0.691) | benchmark_spy_after_tax: 28.7% (bm SR 0.682) | benchmark_qqq_norm: 14.4% (bm SR 0.821) | benchmark_qqq_after_tax: 16.4% (bm SR 0.799)
- **Deflated Sharpe (DSR):** N=6: 92.6% (SR* 0.12) | N=20: 89.4% (SR* 0.18) | N=50: 86.9% (SR* 0.21) | N=100: 85.0% (SR* 0.24)
- **Tail Concentration:** Top 5% (12 trades) = 165.2% of stock P&L (Ex-top-5%: $-93,765 / -13.2R) | Median trade: -1.000R ($-598)
- **Stock R-Mult Test:** t=+2.47 (1-sided p=0.00676) | 5k R-Sum Boot P5/P50/P95: +48.5R / +125.0R / +218.6R (P<=0: 0.32%)
- **20d Block Bootstrap (2000 runs):** Equity P5/P50/P95 = $98,118 / $347,657 / $1,093,247 | Max DD P50/P95 = 42.0% / 64.4% | P(Profit>0)=94.9%, P(Beat SPY)=45.0%
- **Consistency:** 11/13 positive years | Beat SPY in 6/13 years
- **Cost Stress (turnover drag):** +10bp_per_fill: $+220,865 | +20bp_per_fill: $+206,233 | +40bp_per_fill: $+176,968 | +60bp_per_fill: $+147,704

| Sub-period | Return | CAGR | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| 2014-2019 | +81.5% | +10.5% | +0.71 | 22.2% |
| 2020-2022 | +2.4% | +0.8% | +0.18 | 42.5% |
| 2023-2026 | +80.6% | +16.2% | +0.72 | 34.5% |

### Pairwise Daily Return Correlation: `reversal_breakout (breakout_test_sim_2014-01-01_to_2026-12-12_86f85b13.json)` vs `fundamental_turnaround (funamentals_test_sim_2014-01-01_to_2026-12-12_04e375c3.json)` = **0.800**
