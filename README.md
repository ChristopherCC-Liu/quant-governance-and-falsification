> [!NOTE]
> **脱敏展示版（Sanitized Showcase · All Rights Reserved · 非开源仅供招聘与技术审阅）**：个人量化研究治理与防过拟合方法论项目，全部可运行模块均基于确定性合成数据离线一键复现。
> *Sanitized Showcase (All Rights Reserved — Non-Open-Source, Portfolio Inspection Only): Personal quantitative research-governance and falsification toolkit. All runnable modules execute offline on deterministic synthetic market paths.*

# Quant Governance & Falsification Toolkit

**量化研究认识论治理、严格因果校验与反过拟合工具箱**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#quickstart--快速开始)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)
[![Zero External APIs](https://img.shields.io/badge/runtime-100%25%20local%20synthetic-brightgreen.svg)](#quickstart--快速开始)

A self-contained, zero-API-dependency Python reference implementation of four research-governance safeguards designed to expose backtest illusions before capital is risked:

1. **Cryptographic Pre-Registration Lockbox & Hash-Chained Trial Ledger (`lockbox.py`)** — SHA-256 canonical manifest sealing, portable single-process HMAC-SHA256 `HoldoutLockGuard` (`ISSUE` once, `CONSUME` once, `HoldoutLockError` on replay/tamper, inheriting `holdout_start` from the companion seal), and tamper-evident append-only trial ledgers (`prev_row_sha256 -> row_sha256`).
2. **Bit-Level Causality & Intrabar Lookahead Gates (`causality.py`)** — Multi-cutoff **Prefix-Truncation / Mutation Invariance** and **Future-Subbar-Mutation Invariance** (`tol = 1e-12`), paired with a synthetic demonstration catching a 1-line outside-bar OCO lookahead bug.
3. **Wicked-Bar Rademacher Zero-Drift Nulls, DSR / Holm & Metric Hygiene (`falsification.py`)** — Antithetic zero-drift martingale wicked-bar null generator exposing naive coarse-bar intrabar fill illusions vs. causal subbar touch-through conservation, Bailey & López de Prado **Deflated Sharpe Ratio (DSR)**, Bonferroni/Holm FWER gates, and strict separation of `sharpe_ex_rf` vs. `ret_over_vol_rf0`.
4. **Dimensionless Exchange Contract-Multiplier & Settlement-Currency Normalization (`normalization.py`)** — Value-per-price operator (`V_px = tick_value_loss / tick_size`) with automated `assert_multiplier_unit_invariance` checks (COMEX Standard Gold `GC` `100 oz` vs. Micro Gold `MGC` `10 oz`) preventing silent `10×` multiplier and `100×` quote-subunit (`GBP`/`GBX`) fee and cost-gate distortions.

---

## 专有逻辑与护城河脱敏说明 / Proprietary Moat & Redaction Scope

| Scope | Included in This Showcase (Public Methodological Primitives) | Withheld as Proprietary IP (Redacted / Excluded) |
|---|---|---|
| **Governance & Lockbox** | Canonical SHA-256 manifest sealing, portable single-process HMAC `HoldoutLockGuard`, hash-chained `TrialLedger` | Distributed multi-worker lock coordination, crash-recovery journals, hardware-backed key custody |
| **Causality & Alpha** | Prefix-invariance & Future-Subbar-Mutation harness (`1e-12`), toy synthetic outside-bar OCO contrast | Live alpha feature formulations, signal lookback horizons, multi-stage capital-ratchet formulas, microstructure shield rules |
| **Statistical Falsification** | Antithetic Rademacher wicked-bar null generator, DSR, Bonferroni/Holm FWER, `sharpe_ex_rf` vs. `ret_over_vol_rf0` | Full empirical hyperparameter grids, multi-asset portfolio allocation weights, regime-switching thresholds |
| **Execution Normalization** | Dimensionless `V_px = tick_value_loss / tick_size`, COMEX `GC`/`MGC` & `GBP`/`GBX` invariance checks | Live execution state machines, order-routing adapters, real-time telemetry & risk-override bridges |

---

## Architecture / 系统治理流水线架构

```mermaid
flowchart TD
    A["1. Pre-Registration Lockbox (lockbox.py)"] --> B["Canonical Manifest SHA-256 Seal & Single-Use HMAC HoldoutLockGuard"]
    A --> C["Tamper-Evident Hash-Chained TrialLedger (prev_row_sha256 -> row_sha256)"]
    B --> D["2. Strict Causality Gate (causality.py)"]
    C --> D
    D --> E["Prefix-Truncation & Mutation Invariance (tol = 1e-12)"]
    D --> F["Future-Subbar-Mutation Invariance (Post-Entry & Post-Exit Shock Probes)"]
    E --> G["3. Statistical Falsification & Metric Hygiene (falsification.py)"]
    F --> G
    G --> H["Antithetic Rademacher Wicked-Bar Zero-Drift Null"]
    G --> I["Deflated Sharpe Ratio (DSR) + Bonferroni / Holm FWER"]
    G --> J["Strict sharpe_ex_rf vs ret_over_vol_rf0 (Zero RF Double-Deduction)"]
    H --> K["4. Contract Normalization (normalization.py)"]
    I --> K
    J --> K
    K --> L["Dimensionless V_px = tick_value_loss / tick_size & Multiplier Invariance"]
```

---

## Quickstart / 快速开始

Requires Python `3.10+` with `numpy`, `pandas`, and `scipy` (zero external SDKs, zero network calls).

```bash
# 1. Run all 21 automated unit & invariant tests (< 1s)
python3 -m unittest discover -s tests -v

# 2. Run the deterministic 4-pillar end-to-end governance & falsification demo (< 1s)
python3 examples/run_governance_demo.py
```

---

## Reproducible Synthetic Benchmark Output / 确定性合成基准复现结果

All numbers below are generated deterministically by `python3 examples/run_governance_demo.py` on synthetic zero-drift data:

### 1. Cryptographic Lockbox & Hash-Chained Ledger
- **Manifest Sealing**: Canonical JSON SHA-256 + file-byte SHA-256 verified (`True`).
- **Holdout Guard Audit Sequence**: `DENY` (unauthenticated read blocked) -> `ISSUE` (single-use HMAC token) -> `CONSUME` (first authorized evaluation allowed) -> `DENY` (replay attempt blocked via `HoldoutLockError`).
- **Trial Ledger**: 3 hash-chained records verified (`GENESIS -> ... -> head_sha256`), rejecting parameter drift under reused IDs and detecting historical tampering.

### 2. Outside-Bar Lookahead Bug vs. Causal OCO First-Touch (`1,200` coarse bars × `12` subbars = `14,400` bars)

| Simulator (Zero-Drift Synthetic Subbars, `cost = 0.02R`) | Trades | Mean Net R | `t`-stat | Future-Subbar Mutation Gate (`1e-12`) |
|---|---:|---:|---:|---|
| Buggy Outside-Bar Exclusion (`1-line` lookahead) | `541` | `+0.1246 R` | `+3.79` | **FAIL -> CAUGHT (`LeakageError`)** |
| Strictly Causal OCO First-Touch | `613` | `-0.0143 R` | `-0.44` | **PASS (`max_diff = 0.0e+00`)** |

### 3. Antithetic Rademacher Zero-Drift Wicked-Bar Null (`400` paths, `0×` friction)

| Execution Model on Identical Zero-Drift Wicked Bars | `E[W_T / W_0]` | Antithetic Pair SE | `t`-stat vs `1.0` | Verdict |
|---|---:|---:|---:|---|
| Naive Coarse-Bar Intrabar Bounce Fill | `1.07634` | `0.00022` | `+341.52` | **Phantom Alpha Illusion** |
| Strictly Causal Subbar Touch-Through | `0.99998` | `0.00034` | `-0.05` | **Martingale Conserved** |

### 4. Multiple-Testing Deflation, Metric Hygiene & Contract-Multiplier Normalization
- **Deflated Sharpe Ratio** (observed annualized `SR = 1.25`, `N = 1,000` daily obs, `skew = -0.25`, `kurt = 4.5`): `n_trials = 1` gives `SR* = 0.000`, `DSR = 0.9930`; searching `n_trials = 500` raises the hurdle to `SR* = 1.532` and collapses `DSR` to `0.2894`.
- **Metric Hygiene (`rf = 4.5%/yr`)**: `sharpe_ex_rf = 0.9325` is strictly separated from `ret_over_vol_rf0 = 1.2968` with `0.0e+00` funded-vs-excess double-deduction discrepancy.
- **Exchange Contract-Multiplier & Subunit Normalization**:
  - **COMEX `GC` (`100 oz`) vs. `MGC` (`10 oz`)**: `assert_multiplier_unit_invariance` passes at `0.0e+00` error (`10×` ratio: `1` GC contract = `10` MGC contracts = `100 oz` underlying exposure, identical `$0.03/oz` fee).
  - **`10×` Unscaled-Fee Mismatch**: Applying an unscaled `GC` `$3.00/contract` fee onto `10 oz` `MGC` (`V_px = 10.0 USD/$`) produces a **`10.0×` fee inflation** (`$0.03/oz -> $0.30/oz`), pushing `cost/R` from `0.132` (`gate=True`) to `0.240` (`gate=False`) and raising the `0.20R` cost-gate minimum stop from `$1.65` to `$3.00`.
  - **`100×` Quote/Settlement Subunit Mismatch (`GBP` vs. `GBX` pence)**: A `100×` drop in `V_px` (`100.0 -> 1.0`) under an unscaled fixed fee produces an exact **`100.0×` fee inflation**, pushing the `0.20R` cost-gate minimum stop from `1.65` to `16.50`.

---

## Repository Structure / 目录结构

```text
quant-governance-and-falsification/
├── README.md                            # Bilingual overview & reproducible benchmark summary
├── PROCESS_AND_FALSIFICATION_NOTES.md   # Sanitized engineering post-mortems & falsification lessons
├── LICENSE                              # All Rights Reserved (Non-Open-Source Inspection Notice)
├── pyproject.toml                       # Standard Python packaging metadata
├── .gitignore
├── src/
│   └── quant_governance/
│       ├── __init__.py                  # Public API exports
│       ├── lockbox.py                   # Manifest SHA-256 seal, HoldoutLockGuard, TrialLedger
│       ├── causality.py                 # Prefix & Future-Subbar-Mutation gates + OCO contrast
│       ├── falsification.py             # Wicked-bar Rademacher null, DSR, Holm/Bonf, metric hygiene
│       └── normalization.py             # Dimensionless V_px risk sizing & multiplier invariance
├── examples/
│   └── run_governance_demo.py           # Deterministic 4-pillar CLI demo (< 1s)
└── tests/
    └── test_governance.py               # 21 automated unit & invariant tests
```

---

## Engineering Post-Mortems / 工程证伪实录

See [PROCESS_AND_FALSIFICATION_NOTES.md](PROCESS_AND_FALSIFICATION_NOTES.md) for three sanitized engineering case studies from prior research campaigns:
1. Invalidating 13 apparent high-scoring breakout backtests after catching a 1-line outside-bar lookahead exclusion bug.
2. Honestly falsifying and rejecting a GPU-trained causal deep-learning TCN whose purged walk-forward out-of-fold Sharpe turned negative under realistic execution friction and tail-wick slippage.
3. Diagnosing coarse-bar grid backtester optical illusions via wicked-bar Rademacher nulls and preventing `10×`/`100×` contract-multiplier and quote-subunit fee distortions.
