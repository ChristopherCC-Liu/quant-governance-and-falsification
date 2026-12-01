> [!IMPORTANT]
> **【脱敏与知识产权边界说明 / Sanitization & Moat Redaction Notice】**
> 本文档汇总的三个工程证伪案例均已严格脱敏，仅保留具有普适参考价值的方法论诊断、统计失效机制与防御性工程模式。具体特征构造、信号周期窗口、多级资金棘轮公式与微观结构风控盾规则已作为专有研究知识产权抽离保留。

# Engineering Post-Mortems & Falsification Notes

**量化研究证伪实录与防御性工程笔记**

In quantitative research, the highest-leverage engineering work is rarely inventing another feature—it is building automated falsification machinery that kills attractive-looking illusions before any capital is risked. Below are three sanitized post-mortems that directly motivated the four modules in `quant_governance`.

---

## Post-Mortem 1: How a 1-Line Outside-Bar Exclusion Bug Invalidated 13 High-Scoring Backtests

### The Symptom
During an extensive multi-year precious-metal microstructure research campaign (governed by a pre-registered cumulative trial ledger), 13 historical breakout rules across intraday timeframes achieved composite scores of `79.39–98.66 / 100`, apparent positive monthly consistency (`75.9%–100.0%`), and reported net expectancy of `+0.0532R` to `+0.1346R` per trade.

### The Root Cause
An independent audit inspected the nested subbar replay loop inside the entry bar `t = i + 1` and isolated a single filtering statement:

```python
long_hit  = _first_touch(subbars_t, high_i, +1)
short_hit = _first_touch(subbars_t, low_i,  -1)
if (long_hit is None) == (short_hit is None):
    continue
```

At first glance, skipping bars where both `high_i` and `low_i` were touched looked like a harmless "ambiguity filter." Mathematically, however, it violated stopping-time measurability on the subbar filtration $\{\mathcal{F}_{t,u}\}$:

- Let $\tau^+$ and $\tau^-$ be the first subbar touch times of `high_i` and `low_i`, and let the true one-cancels-the-other (OCO) entry stopping time be $\tau_{\text{OCO}} = \min(\tau^+, \tau^-)$.
- Conditioned on entering long at $\tau^+ < \tau^- < \infty$, dropping the bar requires knowing at moment $\tau^+$ whether a **future** subbar $u = \tau^- > \tau^+$ will reverse across the opposite boundary `low_i`.
- Because $\{\tau^- < \infty\} \notin \mathcal{F}_{t, \tau^+}$, the 1-line filter selectively deleted every trade that entered causally and then immediately reversed to stop out inside the same coarse bar (whose omitted trades averaged `-0.3025R` to `-0.7375R`).

### The Honest Outcome & Permanent Defense
When all 13 rules were re-simulated under strictly causal OCO first-touch execution (`tau_oco = min(tau^+, tau^-)`), **all 13 flipped from positive to negative net expectancy** (`-0.0017R` to `-0.0675R`) and were permanently retired as invalidated.

**Engineering Defense Built (`src/quant_governance/causality.py`)**:
- Introduced the machine-checkable **Future-Subbar-Mutation Invariance Test** (`assert_future_subbar_mutation_invariant`, `tol = 1e-12`).
- By holding subbars `[0 .. entry_subbar_idx]` byte-identical and injecting an adversarial reverse shock immediately after entry, any rule conditioned on future intrabar extremes causes historical entries to vanish or flip—triggering an immediate `LeakageError`.
- In our synthetic demo (`examples/run_governance_demo.py`), this exact 1-line bug manufactures `+0.1246R` (`t = +3.79`) from pure zero-drift noise, is caught immediately by the mutation gate, and collapses to `-0.0143R` (`t = -0.44`) under causal OCO execution.

---

## Post-Mortem 2: Honest Falsification of a GPU-Trained Causal TCN under Purged Walk-Forward & Realistic Slippage

### The Hypothesis
Deep sequence models—specifically a multi-block causal dilated temporal convolutional network evaluated across a multi-threshold probability grid—were tested on multi-year multi-resolution spot-gold intraday bars (`~6.0M` base-interval rows) to evaluate whether nonlinear multi-horizon microstructure patterns could outperform simpler rule-based signals after realistic execution costs.

> **[Moat Redaction Note]**: Exact feature formulations, signal horizons, dilation schedules, probability cutoff grids, multi-stage capital-ratchet formulas, and microstructure shield rules are withheld as proprietary research IP.

### Why Causality Alone Was Not Enough
The pipeline passed strict feature prefix-causality verification (`max_abs_diff = 0.0` across feature tensors and rolling indicators at cut boundaries), and training/validation splits were evaluated via expanding purged walk-forward folds to avoid label-overlap leakage.

However, when evaluated strictly out-of-fold (`2016–2024`, across all six tested probability cutoffs) with realistic spread, commission, and intrabar stop-slippage accounting:

| Evaluation Regime (Sanitized Empirical Summary) | Trades (`N` across 6 cutoffs) | Mean Net `R` Range | `t`-stat Range | Annualized Sharpe Range | Decision |
|---|---:|---:|---:|---:|---|
| Purged Walk-Forward OOF (`1×` Friction) | `1,755 – 1,783` | `-0.0488 R` to `-0.0733 R` | `-1.70` to `-2.57` | `-0.51` to `-0.82` | **REJECTED** |
| Purged Walk-Forward OOF (`2×` Stress Friction) | `1,791 – 1,810` | `-0.0953 R` to `-0.1105 R` | `-3.36` to `-3.92` | `-1.11` to `-1.26` | **REJECTED** |

*Note on trade counts*: Under non-overlapping single-position execution, higher adverse `2×` friction triggers stops slightly earlier on marginal positions, freeing the position slot sooner and admitting `~25–36` more subsequent entries across the 9-year window (`1,791–1,810` vs. `1,755–1,783`).

### Lessons Learned
1. **Zero leakage ≠ positive alpha**: Even a cleanly causal GPU model with low in-sample training loss can fail completely out-of-fold once spread, commissions, and tail-wick slippage are modeled honestly.
2. **Never cherry-pick a short favorable sub-window**: A transient positive year inside a short holdout slice (`t = +0.48`, statistically indistinguishable from noise) never overrides an 8-year negative purged out-of-fold track record.
3. **Log rejected trials permanently**: Recording every failed architecture in an append-only hash-chained `TrialLedger` (`src/quant_governance/lockbox.py`) ensures future multiple-testing adjustments (`DSR`, Bonferroni/Holm) reflect the true cumulative search burden rather than survivor bias.

---

## Post-Mortem 3: Coarse-Bar Grid Optical Illusions & Exchange Contract-Multiplier / Subunit Mismatches

### Part A — Coarse-Bar Limit-Fill Optical Illusions
Mean-reversion and grid strategies frequently produce smooth equity curves in coarse-bar (60-min / 240-min / daily) backtesters. The hidden failure mode is **intrabar fill ordering**: whenever a coarse bar's `[Low, High]` range spans both a resting limit buy level and a take-profit level, naive bar-level engines credit a completed profitable round-trip—even when the bar actually made its `High` *before* its `Low` and closed underwater.

**Engineering Defense Built (`src/quant_governance/falsification.py`)**:
- Constructed an **Antithetic Rademacher Zero-Drift Wicked-Bar Null Generator** (`generate_wicked_rademacher_ohlc`) that generates exact arithmetic martingales (`E[P_t | F_{t-1}] == P_{t-1}`, zero Jensen drift) with genuine coarse-bar wicks derived from underlying subbars.
- Under `0×` transaction costs, **no causal strategy can beat `E[W_T / W_0] = 1.0`** on a martingale (Optional Stopping / Martingale Conservation).
- As demonstrated in `run_wicked_bar_grid_falsification`:
  - A naive coarse-bar bounce simulator manufactures `E[W_T / W_0] = 1.07634` (`t = +341.52`) out of pure zero-drift noise—immediately flagging an engine defect.
  - A strictly causal subbar touch-through simulator yields `E[W_T / W_0] = 0.99998` (`t = -0.05`), passing martingale conservation.

### Part B — `10×` Futures Multiplier & `100×` Quote-Subunit Fee Distortions
When porting research pipelines across exchange contract multipliers—such as COMEX Standard Gold Futures (`GC`, `100 oz`, `tick_size = $0.10`, `tick_value = $10.00`) vs. Micro Gold Futures (`MGC`, `10 oz`, `tick_size = $0.10`, `tick_value = $1.00`)—or across quote-subunit conventions (e.g., `GBP` pounds vs. `GBX` pence), unnormalized per-contract fees or tick-value misconfigurations silently corrupt both net PnL and volatility-adjusted cost gates:

- The unified settlement-currency value-per-price operator is $\mathcal{V}_{\text{px}} = \text{tick\_value\_loss} / \text{tick\_size}$:
  - COMEX `GC` (`100 oz`): $\mathcal{V}_{\text{px}} = 100.0\ \text{USD/\$}$; a `$3.00/contract` round-trip fee equals `$0.030/oz`.
  - COMEX `MGC` (`10 oz`): $\mathcal{V}_{\text{px}} = 10.0\ \text{USD/\$}$; applying an unscaled `$3.00/contract` fee inflates effective per-ounce friction **`10×`** (`$0.300/oz`), pushing the `0.20R` cost-gate minimum stop from `$1.65/oz` to `$3.00/oz` and rejecting normal-volatility trades.
  - Quote/settlement currency subunit error (`GBP` vs. `GBX` pence): a `100×` tick-value shift (`V_px: 100.0 -> 1.0`) under an unscaled fixed fee triggers an exact **`100×` fee inflation**, pushing the `0.20R` minimum stop threshold from `1.65` to `16.50` and silently turning positive gross fills deeply negative after fees.

**Engineering Defense Built (`src/quant_governance/normalization.py`)**:
- All risk sizing and cost-to-risk gates operate strictly through dimensionless `V_px = tick_value_loss / tick_size` (`size_position_by_risk`).
- Automated `assert_multiplier_unit_invariance` and `diagnose_multiplier_mismatch` checks verify contract specs before any backtest or simulation campaign is accepted.
