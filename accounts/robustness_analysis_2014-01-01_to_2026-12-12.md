# Robustness Analysis — `accounts/` Backtests (`2014-01-02` → `2026-12-11`)

> Note on dates: the files are named `test_sim_2014-01-01_to_2026-12-12.json` and the last processed session is `2026-12-11`. All runs start with `$100,000`, `entry_fill_mode: "close"`, `slippage_bps: 5.0`, commission `max($5.00, $0.01/share) per side`, and 25% Israeli real-gain (Mozes / Sec. 92) tax deducted on sale.

---

## Executive Verdict

**In a taxable Israeli account, NONE of the 7 strategies beat QLD buy-and-hold (`~$1.72M` after-tax, `~$2.25M` pre-tax) over `2014-01-02` → `2026-12-11`.** However, the gap is driven by **three concrete, diagnosable factors** rather than a lack of underlying edge:

1. **Split-adjusted commission bug (`-5.8%` to `-12.7%` compounded drag):** `calc_commission()` charges `$0.01/share` with no cap on backward split-adjusted share counts. In 2014–2017, `TQQQ` traded around `$1.26`–`$1.42` split-adjusted, so a `$100k` order bought `~78,542` shares and paid **`$785` per side (`~1.5%–1.6%` round-trip!)**. Fixing just that commission artifact moves `tqqq_qqq_ema_relvol` from `$1.53M` → **`~$1.72M`** (essentially tied with QLD after-tax, with **48.5% Max DD vs ~63.7%**).
2. **Israeli taxable-account realization drag + no loss carryback (`-46.8%` to `-49.8%` wealth drag vs `-23.7%` for QLD B&H):** Reconstructing the exact tax-free compounding curves (reinvesting every `cumulative_tax_usd` delta, including intra-year refunds) shows **all three TQQQ strategies crush QLD pre-tax**:
   - `tqqq_qqq_gld_shy`: **`$3.00M`** (`30.23%` CAGR, SR `0.79`, MDD `56.7%`)
   - `tqqq_qqq_ema_relvol`: **`$3.05M`** (`30.41%` CAGR, SR **`0.85`**, MDD **`47.7%`**)
   - `tqqq_qqq_relvol`: **`$2.85M`** (`29.73%` CAGR, SR **`0.85`**, MDD **`43.7%`**)
   - vs **QLD B&H pre-tax**: `~$2.25M` (`27.27%` CAGR, MDD `~63.7%`).
   Under Section 92, active strategies pay large cash taxes during bull exits (e.g., `$206k` on `2024-05-03`), forfeit compounding, and then end `2026` holding **`₪1.09M`–`₪1.34M`** in unusable loss carryforward.
3. **One late-2026 whipsaw flipped the headline result (period fragility):** At **`2025-12-31`**, both `tqqq_qqq_ema_relvol` (`$1.94M`, `28.2%` CAGR, SR `0.81`) and `tqqq_qqq_relvol` (`$1.92M`, `28.1%` CAGR, SR `0.82`) **beat QLD B&H (`~$1.74M` after-tax at end-2025)** with much lower drawdowns (`41%–48%` vs `~63.7%`). In `2026` (`QQQ +4.3%`, `QLD -1.4%`), both strategies stepped out of TQQQ in April, bought back in on `2026-09-01 @ $69.18`, and sold on `2026-11-05 @ $50.44` (**`-27.1%` / `-$550k`–`-$570k`**).

---

## 1. Full Headline Comparison (`2014-01-02` → `2026-12-11`, `$100k` Start)

| Strategy | Ending Eq | After-Tax Eq | CAGR | Vol | Max DD | Cur DD | Sharpe | Sortino | Calmar | Trades | WR | PF | Paid Tax | LCF (ILS) | Comm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **QLD B&H (est. from fills)** | **~$2,253,930** | **~$1,719,533** | **~24.6%** | — | ~63.7%* | — | ~0.84* | — | — | 1 | — | — | — | — | — |
| `QQQ` B&H (in JSON) | $734,009 | $576,710 | 14.53% | 21.7% | 35.62% | — | 0.82 | — | 0.47 | 1 | — | — | — | — | — |
| `SPY` B&H (in JSON) | $385,573 | $315,382 | 9.30% | 17.3% | 34.10% | — | 0.69 | — | 0.32 | 1 | — | — | — | — | — |
| `tqqq_qqq_gld_shy` | $1,597,493 | $1,597,468 | 24.03% | 48.8% | **61.90%** | 45.44% | 0.69 | 0.93 | 0.39 | 35 | 57.1% | 3.64 | $456,463 | ₪0 | $11,913 |
| `tqqq_qqq_ema_relvol` | $1,531,921 | $1,531,804 | 23.63% | 41.9% | 48.49% | 40.13% | **0.72** | **0.98** | 0.49 | 58 | 63.8% | 2.50 | $497,889 | ₪1,091,466 | $20,077 |
| `tqqq_qqq_relvol` | $1,468,705 | $1,468,682 | 23.22% | 41.1% | **43.47%** | 40.49% | **0.72** | 0.97 | **0.53** | 68 | 58.8% | 2.34 | $517,607 | ₪1,337,627 | $23,698 |
| `qld_qqq_5050` | $1,254,194 | $1,014,363 | 21.66% | 32.2% | 51.14% | 24.18% | **0.77** | **1.08** | 0.42 | 13 | 100.0% | — | $61,152 | ₪0 | $354 |
| `qld_qqq_gld_shy` | $904,578 | $904,564 | 18.64% | 34.0% | 47.62% | 29.84% | 0.68 | 0.91 | 0.39 | 35 | 57.1% | 4.60 | $237,977 | ₪0 | $5,414 |
| `qld_qqq_shy` | $842,780 | $842,767 | 17.99% | 33.8% | 47.62% | 29.84% | 0.66 | 0.89 | 0.38 | 28 | 53.6% | 4.54 | $224,811 | ₪0 | $5,365 |
| `qld_qqq_relvol` | $816,699 | $816,686 | 17.70% | 29.7% | **35.21%** | 28.31% | 0.70 | 0.95 | 0.50 | 68 | 61.8% | 2.67 | $226,691 | ₪297,771 | $11,189 |

\*QLD pre-tax reconstructed directly from simulation fills (`2014-01-02 @ $3.0662` → `2026-12-11 @ $69.11` = `22.54x`); QLD after-tax applies the exact QQQ benchmark effective exit-tax ratio (`24.81%`). Historical QLD MDD/SR reference from `bot/README.md`.

---

## 2. Tax-Free Counterfactual (Separating Signal Edge vs Tax Drag)

Reinvesting every day's `cumulative_tax_usd` change (exact, unclamped, including intra-year Section 92 refunds) back into the strategy's own daily return:

| Strategy | Tax-Free Eq | TF CAGR | TF Max DD | TF Sharpe | After-Tax Eq | Total Drag | Drag % | Est. Single-Exit-Tax (24.81%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tqqq_qqq_ema_relvol` | **$3,053,739** | **30.41%** | 47.73% | **0.85** | $1,531,804 | $1,521,935 | **49.8%** | **$2,320,917** |
| `tqqq_qqq_gld_shy` | $3,001,151 | 30.23% | 56.71% | 0.79 | $1,597,468 | $1,403,683 | 46.8% | $2,281,375 |
| `tqqq_qqq_relvol` | $2,854,882 | 29.73% | **43.73%** | **0.85** | $1,468,682 | $1,386,200 | 48.6% | $2,171,396 |
| `qld_qqq_gld_shy` | $1,534,268 | 23.59% | 41.28% | 0.80 | $904,564 | $629,705 | 41.0% | — |
| `qld_qqq_shy` | $1,424,536 | 22.88% | 41.28% | 0.79 | $842,767 | $581,769 | 40.8% | — |
| `qld_qqq_5050` | $1,389,983 | 22.63% | 49.97% | 0.80 | $1,014,363 | $375,619 | 27.0% | — |
| `qld_qqq_relvol` | $1,374,236 | 22.54% | **32.63%** | 0.84 | $816,686 | $557,549 | 40.6% | — |

**Key takeaway:** Active regime switching works **before tax** (`+$600k` to `+$800k` over QLD pre-tax with `16–20` percentage points lower drawdown). In a **tax-deferred** wrapper (IRA / Keren Hishtalmut-style), `tqqq_qqq_ema_relvol` would turn into `~$2.32M` after a single exit tax — **+$600k ahead of QLD**. In a **taxable** account that withholds 25% on every flip, the tax drag **doubles** (`~50%` vs `~24%` for B&H).

---

## 3. Split-Adjusted Commission Bug Impact

Because `calc_commission(shares)` in `bot/portfolio_bot.py` uses `max($5.00, $0.01 * shares)` on backward split-adjusted prices with no % cap:
- `tqqq_qqq_relvol`: **`12.73%`** cumulative excess drag (`$23,698` commissions; `$12,661` in 2014–2017 alone) → est. clean AT `~$1.68M`
- `tqqq_qqq_ema_relvol`: **`10.86%`** cumulative excess drag (`$20,077` commissions; `$10,946` in 2014–2017 alone) → est. clean AT `~$1.72M`
- `qld_qqq_relvol`: **`6.56%`** cumulative excess drag
- `tqqq_qqq_gld_shy`: **`5.75%`** cumulative excess drag → est. clean AT `~$1.69M`
- `qld_qqq_gld_shy` / `qld_qqq_shy`: `~2.85%` excess drag
- `qld_qqq_5050`: `1.67%` excess drag

---

## 4. Period Fragility & Regime Dependence

### Sub-Period Returns (%)
| Period | SPY | QQQ | `qld_5050` | `qld_gld_shy` | `qld_relvol` | `tqqq_ema_rel` | `tqqq_gld_shy` | `tqqq_relvol` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2014–2016 | +22.2 | +35.8 | +54.7 | +15.4 | +3.9 | **0.0** | +14.2 | **-3.1** |
| 2017–2019 | +44.0 | +79.4 | +123.7 | +135.7 | +102.9 | +185.8 | +230.9 | +149.6 |
| 2020–2021 | +47.6 | +87.1 | +131.7 | +115.2 | +124.7 | **+227.3** | +178.2 | **+214.5** |
| 2022 | -19.5 | -33.1 | -47.7 | -28.6 | -18.9 | **-18.4** | -37.4 | **-18.9** |
| 2023–2024 | +53.3 | +92.0 | +140.8 | +172.7 | +114.2 | +131.2 | **+281.0** | +170.1 |
| **2025** | +16.4 | +20.2 | +23.9 | **-20.3** | +10.4 | +11.1 | **-33.4** | +16.2 |
| **2026** | +3.4 | +4.3 | +0.6 | +0.2 | -9.7 | **-21.1** | -3.3 | **-23.4** |

### Leave-One-Year-Out CAGR (%)
- `tqqq_qqq_ema_relvol`: Full `23.46%` | Min `15.88%` (ex-2020) | Max `28.15%` (ex-2026) | Spread **`12.27%`**
- `tqqq_qqq_relvol`: Full `23.06%` | Min `15.86%` (ex-2020) | Max `28.01%` (ex-2026) | Spread **`12.15%`**
- `tqqq_qqq_gld_shy`: Full `23.86%` | Min `17.05%` (ex-2023) | Max `31.10%` (ex-2022) | Spread **`14.06%`**
- `qld_qqq_5050`: Full `21.50%` | Min `17.44%` (ex-2023) | Max `30.35%` (ex-2022) | Spread `12.91%`

### 2025 vs 2026 Lagging-Vol Whipsaw
- **2025 (fast V-crash):** Fixed-vol (`28% ± 4%`) stayed in TQQQ too long and crashed **`-61.9%`** peak-to-trough (`2024-12-16` → `2025-04-08`), finishing 2025 at `-33.4%`. Relative-vol (`vol20/vol252`) stepped down a month earlier (`2025-03-07/10`) and finished 2025 **`+11%` to `+16%`**.
- **2026 (choppy sideways bull):** Both relvol models stepped down in April (`$48–$51`), bought back on `2026-09-01 @ $69.18`, and sold on `2026-11-05 @ $50.44` (`-27.1%`, `-$550k` to `-$570k`). Fixed-vol `tqqq_qqq_gld_shy` suffered the same pattern (`2026-07-22 @ $70.32` → `2026-11-05 @ $50.44`, `-$586k`).

---

## 5. Trade Concentration & Robustness Assessment

| Strategy | Closed Trades | Top-1 Share | Top-2 Share | Top-3 Share | Worst Trade | `<=30d` Whipsaws | Whipsaw P&L |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qld_qqq_5050` | 11 | 20.6% | 38.6% | 55.6% | +$1,446 | 0 | $0 |
| `qld_qqq_gld_shy` | 34 | 42.3% | 73.1% | 84.6% | -$195,030 | 10 | +$36,057 |
| `qld_qqq_shy` | 27 | 42.4% | 73.8% | 85.8% | -$181,707 | 8 | +$32,799 |
| `qld_qqq_relvol` | 67 | 47.2% | 64.7% | 79.7% | -$178,055 | 20 | -$39,646 |
| `tqqq_qqq_gld_shy` | 34 | **56.2%** | **87.5%** | **97.3%** | -$585,789 | 10 | +$57,924 |
| `tqqq_qqq_ema_relvol` | 56 | **47.4%** | **75.6%** | **95.7%** | -$569,716 | 14 | **-$321,322** |
| `tqqq_qqq_relvol` | 67 | **62.6%** | **79.6%** | **95.7%** | -$549,493 | 20 | **-$256,650** |

**Concentration warning:** Across all three TQQQ strategies, the **top 3 closed trades account for `95.7%`–`97.3%` of cumulative realized P&L**, and `<=30d` whipsaws cost `tqqq_qqq_ema_relvol` **`-$321k`** and `tqqq_qqq_relvol` **`-$257k`** (plus realized tax drag on preceding wins). On a statistical Sharpe basis (`accounts/research_audit_2014-01-01_to_2026-12-12.md`), **PSR of beating QQQ after-tax is only `31.5%`–`46.0%`** for all 7 strategies — meaning the 2014–2026 sample alone does **not** statistically prove higher Sharpe than QQQ.

### Practical Robustness Ranking
1. **Least fragile / most robust structure:** **50/50 split of `tqqq_qqq_ema_relvol` + `tqqq_qqq_relvol`** (two isolated accounts, zero cross-rebalance tax): `$1.50M` AT (`23.43%` CAGR, **`43.03%` MDD**, Calmar **`0.54`**; tax-free **`$3.15M`**, SR **`0.87`**).
2. **Lowest drawdown / highest risk-adjusted (2x):** `qld_qqq_relvol` (`35.2%` MDD, 10/13 positive years, beats QQQ in 100% of rolling 10Y windows).
3. **Simplest / zero timing parameters:** `qld_qqq_5050` (highest actual after-tax Sharpe `0.77`, 11/13 positive years, beats SPY 10/13 years, lowest tax drag `27%`), though still `51.1%` Max DD and lower total return than QLD B&H.
4. **Most parameter/regime fragile:** Fixed-vol `tqqq_qqq_gld_shy` (hardcoded `28%` vol cap caused a `61.9%` crash in 2025 — essentially no drawdown protection vs QLD B&H).

---

## 6. Recommended Next Steps
1. **Fix `calc_commission()` in `bot/portfolio_bot.py`** to cap per-share commissions (e.g. IBKR Pro's `1%` cap or unadjusted share count / basis-point model) and re-run `2014-01-01` → `2026-12-12` into `accounts/`.
2. **Run `--full-replay` plateau grids** via `bot/research_suite.py --full-replay` (now defaulting to `accounts/research`) to verify parameter plateaus on the actual `close`-fill simulation engine including 2026.
3. **Test lower-turnover variants for taxable accounts** (e.g., holding `QLD` in calm bull and switching to `QQQ`/`SHY` only on slower regime changes, or running the active TQQQ strategy inside a tax-deferred account where it outperforms QLD by `+$500k–$600k`).
