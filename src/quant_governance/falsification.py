"""Wicked-Bar Rademacher Zero-Drift Nulls, Multiple-Testing Gates & Metric Hygiene.

Provides three quantitative falsification and statistical governance tools:

1. Antithetic Rademacher Zero-Drift Wicked-Bar Null Generator & Grid Falsifier:
   - `generate_wicked_rademacher_ohlc`: Builds exact arithmetic-martingale subbar paths
     (`E[P_t | F_{t-1}] == P_{t-1}`, zero Jensen drift) using antithetic `(S, -S)`
     Rademacher sign pairs and aggregates them into coarse OHLC bars with genuine wicks.
   - `run_wicked_bar_grid_falsification`: Runs an identical limit-grid mean-reversion rule
     on those zero-drift wicked bars under (a) a naive coarse-bar intrabar bounce model
     (which manufactures phantom positive wealth and extreme `t`-stats from pure noise)
     vs. (b) a strictly causal subbar touch-through simulator (which obeys martingale
     wealth conservation `E[W] ≈ 1.0`, exposing the coarse-bar optical illusion).
2. Multiple-Testing & Backtest-Overfitting Adjustments:
   - `deflated_sharpe_ratio`: Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.
   - `bonferroni_adjust` & `holm_bonferroni_adjust`: Step-down FWER p-value adjustments.
3. Strict Metric Naming & Risk-Free Deduction Hygiene:
   - `compute_hygienic_metrics`: Separates `sharpe_ex_rf` (excess return over risk-free)
     from `ret_over_vol_rf0` (raw return / volatility at `rf=0`), never aliasing raw
     `ret/vol` as `"sharpe"`, and guards against risk-free double-deduction.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


class AccountingInvariantError(AssertionError):
    """Raised when risk-free deduction or return accounting invariants are violated."""


# ---------------------------------------------------------------------------
# 1. Antithetic Rademacher Zero-Drift Wicked-Bar Null & Falsification Demo
# ---------------------------------------------------------------------------


def generate_wicked_rademacher_ohlc(
    *,
    n_paths: int = 400,
    n_coarse_bars: int = 180,
    subbars_per_bar: int = 12,
    step_sigma: float = 0.0018,
    base_price: float = 2000.0,
    antithetic: bool = True,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Generate exact arithmetic-martingale subbar paths aggregated into wicked coarse OHLC bars.

    Every subbar return is `r_t = |z_t| * s_t` where `s_t in {-1, +1}` is i.i.d. Rademacher.
    With `antithetic=True` and even `n_paths`, paths `[0..H-1]` and `[H..2H-1]` share
    exact return magnitudes with negated Rademacher signs `(S, -S)`, ensuring exact
    martingale symmetry `E[P_t | F_{t-1}] == P_{t-1}` (zero Jensen drift) while producing
    realistic intrabar high/low wicks when aggregated into coarse OHLC bars.
    """
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}.")
    if antithetic and (n_paths % 2 != 0):
        raise ValueError("n_paths must be even when antithetic=True.")
    if n_coarse_bars < 5:
        raise ValueError("n_coarse_bars must be >= 5.")
    if subbars_per_bar < 2:
        raise ValueError("subbars_per_bar must be >= 2.")
    if not math.isfinite(base_price) or base_price <= 0.0:
        raise ValueError("base_price must be positive and finite.")
    if not math.isfinite(step_sigma) or step_sigma <= 0.0:
        raise ValueError("step_sigma must be positive and finite.")

    n_steps = n_coarse_bars * subbars_per_bar
    rng_mag = np.random.default_rng(int(seed))
    rng_sign = np.random.default_rng(int(seed) + 99991)

    if antithetic:
        half = n_paths // 2
        # Mildly clustered positive step magnitudes (bounded to prevent negative prices)
        raw_mag = np.abs(rng_mag.normal(0.0, step_sigma, size=(half, n_steps)))
        mag = np.clip(raw_mag, 0.0, 0.08)
        signs = np.where(rng_sign.integers(0, 2, size=(half, n_steps)) == 0, -1.0, 1.0)
        pos_r = mag * signs
        r_rad = np.vstack([pos_r, -pos_r])
    else:
        raw_mag = np.abs(rng_mag.normal(0.0, step_sigma, size=(n_paths, n_steps)))
        mag = np.clip(raw_mag, 0.0, 0.08)
        signs = np.where(rng_sign.integers(0, 2, size=(n_paths, n_steps)) == 0, -1.0, 1.0)
        r_rad = mag * signs

    # Exact arithmetic martingale: P[:, t] = P[:, t-1] * (1 + r_t)
    sub_prices = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    sub_prices[:, 0] = float(base_price)
    sub_prices[:, 1:] = float(base_price) * np.cumprod(1.0 + r_rad, axis=1)

    # Aggregate into coarse OHLC bars preserving genuine intrabar wicks
    # Bar t spans subbar path points [t*M .. (t+1)*M] inclusive (open at t*M, close at (t+1)*M)
    o_mat = np.empty((n_paths, n_coarse_bars), dtype=np.float64)
    h_mat = np.empty((n_paths, n_coarse_bars), dtype=np.float64)
    l_mat = np.empty((n_paths, n_coarse_bars), dtype=np.float64)
    c_mat = np.empty((n_paths, n_coarse_bars), dtype=np.float64)

    for b in range(n_coarse_bars):
        seg = sub_prices[:, b * subbars_per_bar : (b + 1) * subbars_per_bar + 1]
        o_mat[:, b] = seg[:, 0]
        h_mat[:, b] = np.max(seg, axis=1)
        l_mat[:, b] = np.min(seg, axis=1)
        c_mat[:, b] = seg[:, -1]

    return {
        "open": o_mat,
        "high": h_mat,
        "low": l_mat,
        "close": c_mat,
        "subbar_prices": sub_prices,
        "base_price": float(base_price),
        "n_paths": int(n_paths),
        "n_coarse_bars": int(n_coarse_bars),
        "subbars_per_bar": int(subbars_per_bar),
        "antithetic": bool(antithetic),
    }


def _antithetic_wealth_stats(wealth_ratios: np.ndarray, *, antithetic: bool) -> dict[str, float]:
    """Summarize final wealth ratios (`W_T / W_0`) with antithetic pair standard error & t-stat."""
    w = np.asarray(wealth_ratios, dtype=np.float64)
    n = len(w)
    mean_w = float(np.mean(w))
    median_w = float(np.median(w))
    std_w = float(np.std(w, ddof=1)) if n > 1 else 0.0
    se_iid = std_w / math.sqrt(n) if n > 0 else 0.0

    if antithetic and n >= 4 and (n % 2 == 0):
        half = n // 2
        pair_means = 0.5 * (w[:half] + w[half:])
        pair_se = float(np.std(pair_means, ddof=1) / math.sqrt(half))
    else:
        pair_se = se_iid

    t_stat = float((mean_w - 1.0) / pair_se) if pair_se > 1e-15 else 0.0
    return {
        "n_paths": int(n),
        "mean_wealth_ratio": mean_w,
        "median_wealth_ratio": median_w,
        "abs_dev_from_1": abs(mean_w - 1.0),
        "se_iid": se_iid,
        "pair_se": pair_se,
        "t_stat_vs_1": t_stat,
    }


def run_wicked_bar_grid_falsification(
    *,
    n_paths: int = 400,
    n_coarse_bars: int = 180,
    subbars_per_bar: int = 12,
    step_sigma: float = 0.0018,
    grid_step_frac: float = 0.004,
    tp_frac: float = 0.004,
    notional_frac: float = 0.25,
    base_price: float = 2000.0,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Contrast naive coarse-bar limit-grid fills vs. causal subbar fills on zero-drift wicked bars.

    Strategy under test (0x friction, pure martingale conservation check):
    - On each coarse bar `t`, rest a buy-limit order at `entry_lvl = open[t] * (1 - grid_step_frac)`
      with take-profit at `tp_lvl = entry_lvl * (1 + tp_frac)` (1 unit active at a time).
    - **Naive coarse-bar engine (`naive_coarse_bar`)**: Assumes that whenever `low[t] <= entry_lvl`
      AND `high[t] >= tp_lvl` inside the same coarse bar `t`, the limit order filled at the wick
      low and bounced to take profit in that same bar—ignoring whether `high[t]` occurred BEFORE
      `low[t]`! This is a textbook coarse-bar intrabar ordering illusion.
    - **Causal subbar touch-through engine (`causal_subbar`)**: Evaluates the exact chronological
      subbar path `subbar_prices[p, k]`. Entry triggers only when price touches/crosses `entry_lvl`,
      and TP can ONLY trigger on a strictly later subbar `k' > k`. Open positions at horizon end
      are marked to market at the final price.
    """
    bundle = generate_wicked_rademacher_ohlc(
        n_paths=n_paths,
        n_coarse_bars=n_coarse_bars,
        subbars_per_bar=subbars_per_bar,
        step_sigma=step_sigma,
        base_price=base_price,
        antithetic=True,
        seed=seed,
    )
    o_mat = bundle["open"]
    h_mat = bundle["high"]
    l_mat = bundle["low"]
    c_mat = bundle["close"]
    sub = bundle["subbar_prices"]

    naive_wealth = np.ones(n_paths, dtype=np.float64)
    causal_wealth = np.ones(n_paths, dtype=np.float64)
    naive_trades = np.zeros(n_paths, dtype=np.int64)
    causal_trades = np.zeros(n_paths, dtype=np.int64)

    for p in range(n_paths):
        # --- (A) Naive coarse-bar simulator (optimistic intrabar low-then-high fill) ---
        in_pos = False
        entry_px = 0.0
        tp_px = 0.0
        units = 0.0
        cash_pnl = 0.0
        t_cnt = 0

        for b in range(n_coarse_bars):
            lo, hi, op = l_mat[p, b], h_mat[p, b], o_mat[p, b]
            if not in_pos:
                lim = op * (1.0 - grid_step_frac)
                if lo <= lim:
                    entry_px = lim
                    tp_px = entry_px * (1.0 + tp_frac)
                    units = notional_frac / entry_px
                    in_pos = True
                    # BUGGY OPTIMISTIC SAME-BAR FILL: assumes high happened after low
                    if hi >= tp_px:
                        cash_pnl += units * (tp_px - entry_px)
                        in_pos = False
                        t_cnt += 1
            else:
                if hi >= tp_px:
                    cash_pnl += units * (tp_px - entry_px)
                    in_pos = False
                    t_cnt += 1
        if in_pos:
            cash_pnl += units * (c_mat[p, -1] - entry_px)
        naive_wealth[p] = 1.0 + cash_pnl
        naive_trades[p] = t_cnt

        # --- (B) Strictly causal chronological subbar simulator ---
        in_pos = False
        entry_px = 0.0
        tp_px = 0.0
        units = 0.0
        cash_pnl = 0.0
        t_cnt = 0

        for b in range(n_coarse_bars):
            bar_open = o_mat[p, b]
            lim = bar_open * (1.0 - grid_step_frac)
            k0 = b * subbars_per_bar
            k1 = (b + 1) * subbars_per_bar
            # Walk subbars strictly in time order k = k0+1 .. k1
            for k in range(k0 + 1, k1 + 1):
                px = sub[p, k]
                if not in_pos:
                    if px <= lim:
                        # Conservative causal fill at actual traded subbar price `px <= lim`
                        # (touch-through fill: zero free limit-price teleportation)
                        entry_px = px
                        tp_px = lim * (1.0 + tp_frac)
                        units = notional_frac / entry_px
                        in_pos = True
                else:
                    if px >= tp_px:
                        cash_pnl += units * (px - entry_px)
                        in_pos = False
                        t_cnt += 1
        if in_pos:
            cash_pnl += units * (sub[p, -1] - entry_px)
        causal_wealth[p] = 1.0 + cash_pnl
        causal_trades[p] = t_cnt

    naive_stats = _antithetic_wealth_stats(naive_wealth, antithetic=True)
    causal_stats = _antithetic_wealth_stats(causal_wealth, antithetic=True)
    naive_stats["mean_completed_trades"] = float(np.mean(naive_trades))
    causal_stats["mean_completed_trades"] = float(np.mean(causal_trades))

    return {
        "n_paths": int(n_paths),
        "n_coarse_bars": int(n_coarse_bars),
        "subbars_per_bar": int(subbars_per_bar),
        "naive_coarse_bar": naive_stats,
        "causal_subbar": causal_stats,
        "martingale_conservation_passed": bool(abs(causal_stats["t_stat_vs_1"]) < 3.0),
        "coarse_bar_illusion_detected": bool(naive_stats["t_stat_vs_1"] > 5.0),
    }


# ---------------------------------------------------------------------------
# 2. Deflated Sharpe Ratio (DSR) & Bonferroni / Holm Multiple-Testing Gates
# ---------------------------------------------------------------------------


def deflated_sharpe_ratio(
    sr_ann: float,
    n_obs: int,
    skew: float,
    kurtosis_total: float,
    n_trials: int,
    sr_trials_std_ann: float | None = None,
    *,
    ann_factor: float = 252.0,
) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability and benchmark `SR*`.

    Parameters
    ----------
    sr_ann:
        Observed annualized Sharpe ratio of the candidate strategy.
    n_obs:
        Number of return observations (e.g., trading days or independent trades).
    skew:
        Sample skewness of returns.
    kurtosis_total:
        Total (non-excess) sample kurtosis of returns (`3.0` for Gaussian).
    n_trials:
        Cumulative number of trials searched (`M >= 1`).
    sr_trials_std_ann:
        Optional cross-trial annualized Sharpe standard deviation. If omitted,
        falls back to the standard IID approximation `sqrt(ann_factor / n_obs)`.
    ann_factor:
        Annualization factor (e.g. `252.0` for daily returns, `12.0` for monthly).

    Returns
    -------
    (dsr_prob, sr_star_ann):
        Probability that true Sharpe exceeds the multiple-testing threshold `SR*`,
        and the annualized expected maximum null Sharpe `SR*`.
    """
    if n_obs < 10 or n_trials < 1:
        return 0.5, 0.0
    sqrt_ann = math.sqrt(float(ann_factor))
    sr_d = float(sr_ann) / sqrt_ann

    if n_trials == 1:
        sr_star_d = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        e_max_z = (1.0 - euler_gamma) * z1 + euler_gamma * z2
        sigma_sr_d = (
            float(sr_trials_std_ann) / sqrt_ann
            if sr_trials_std_ann is not None and sr_trials_std_ann > 1e-9
            else 1.0 / math.sqrt(n_obs)
        )
        sr_star_d = sigma_sr_d * e_max_z

    denom_var = max(
        1.0 - float(skew) * sr_d + ((float(kurtosis_total) - 1.0) / 4.0) * (sr_d**2),
        1e-8,
    )
    z_stat = (sr_d - sr_star_d) * math.sqrt(max(n_obs - 1, 1)) / math.sqrt(denom_var)
    return float(norm.cdf(z_stat)), float(sr_star_d * sqrt_ann)


def bonferroni_adjust(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
    n_total_trials: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Bonferroni FWER adjustment supporting either family size `len(p_values)` or ledger `n_total_trials`."""
    m = int(n_total_trials) if n_total_trials is not None else len(p_values)
    if m < len(p_values):
        raise ValueError("n_total_trials cannot be smaller than len(p_values).")
    out: dict[str, dict[str, Any]] = {}
    for name, p in p_values.items():
        if p is None or not math.isfinite(float(p)):
            out[name] = {"raw_p": float("nan"), "adj_p": 1.0, "reject_null": False}
            continue
        raw = max(0.0, min(1.0, float(p)))
        adj = min(1.0, raw * max(m, 1))
        out[name] = {"raw_p": raw, "adj_p": adj, "reject_null": bool(adj <= alpha)}
    return out


def holm_bonferroni_adjust(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down family-wise error rate adjustment with step-down adjusted p-values."""
    k = len(p_values)
    if k == 0:
        return {}

    def _sort_key(item: tuple[str, float]) -> tuple[int, float, str]:
        name, val = item
        if val is None or not math.isfinite(float(val)):
            return (1, float("inf"), name)
        return (0, float(val), name)

    sorted_items = sorted(p_values.items(), key=_sort_key)
    out: dict[str, dict[str, Any]] = {}
    running_adj_p = 0.0
    all_rejected_so_far = True

    for rank_0, (name, pval) in enumerate(sorted_items):
        multiplier = k - rank_0
        if pval is None or not math.isfinite(float(pval)):
            all_rejected_so_far = False
            out[name] = {"raw_p": float("nan"), "adj_p": 1.0, "reject_null": False}
            continue
        raw = max(0.0, min(1.0, float(pval)))
        adj = min(1.0, max(running_adj_p, raw * multiplier))
        running_adj_p = adj
        threshold = alpha / multiplier
        if all_rejected_so_far and raw <= threshold:
            rejected = True
        else:
            all_rejected_so_far = False
            rejected = False
        out[name] = {"raw_p": raw, "adj_p": adj, "reject_null": rejected}

    return out


# ---------------------------------------------------------------------------
# 3. Strict Metric Naming & Risk-Free Double-Deduction Hygiene
# ---------------------------------------------------------------------------


def _align_rf(rf_daily: pd.Series | float, idx: pd.DatetimeIndex) -> pd.Series:
    if isinstance(rf_daily, pd.Series):
        if not isinstance(rf_daily.index, pd.DatetimeIndex):
            raise TypeError("rf_daily Series must have a DatetimeIndex.")
        aligned = rf_daily.reindex(idx)
        if aligned.isna().any():
            raise ValueError("rf_daily is missing dates required by daily_ret index.")
        return aligned.astype(float)
    val = float(rf_daily)
    if not math.isfinite(val):
        raise ValueError(f"rf_daily must be finite, got {rf_daily!r}.")
    return pd.Series(val, index=idx, dtype=float)


def compute_hygienic_metrics(
    daily_ret: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    *,
    ann_factor: float = 252.0,
    is_excess_input: bool = False,
) -> dict[str, float]:
    """Compute standardized performance metrics with strict `sharpe_ex_rf` vs `ret_over_vol_rf0` separation.

    Invariants:
    - Never aliases raw `ret/vol` as `"sharpe"`.
    - Prevents risk-free double-deduction:
      * `is_excess_input=False` (funded total return): `r_tot = r`, `r_ex = r - rf`.
      * `is_excess_input=True` (already excess return): `r_ex = r`, `r_tot = r + rf`.
    """
    if not isinstance(daily_ret, pd.Series) or not isinstance(daily_ret.index, pd.DatetimeIndex):
        raise TypeError("daily_ret must be a pandas.Series with a DatetimeIndex.")
    r = pd.to_numeric(daily_ret, errors="coerce").dropna().astype(float).sort_index()
    if len(r) < 2:
        raise ValueError("daily_ret must contain at least 2 valid observations.")

    rf = _align_rf(rf_daily, r.index)
    if is_excess_input:
        r_ex = r
        r_tot = r + rf
    else:
        r_tot = r
        r_ex = r - rf

    sqrt_ann = math.sqrt(float(ann_factor))
    vol_tot = float(r_tot.std(ddof=1))
    vol_ex = float(r_ex.std(ddof=1))

    sharpe_ex_rf = float((r_ex.mean() / vol_ex) * sqrt_ann) if vol_ex > 1e-12 else 0.0
    ret_over_vol_rf0 = float((r_tot.mean() / vol_tot) * sqrt_ann) if vol_tot > 1e-12 else 0.0

    # Calendar-day CAGR
    cal_days = max((r_tot.index[-1] - r_tot.index[0]).days + 1, 1)
    years = cal_days / 365.25
    equity = (1.0 + r_tot).cumprod()
    final_eq = float(equity.iloc[-1])
    cagr = float(final_eq ** (1.0 / years) - 1.0) if final_eq > 0.0 else -1.0
    running_peak = equity.cummax()
    max_dd = float((equity / running_peak - 1.0).min())

    return {
        "n_obs": float(len(r_tot)),
        "cagr": cagr,
        "ann_vol_tot": float(vol_tot * sqrt_ann),
        "ann_vol_ex": float(vol_ex * sqrt_ann),
        "sharpe_ex_rf": sharpe_ex_rf,
        "ret_over_vol_rf0": ret_over_vol_rf0,
        "max_drawdown": max_dd,
        "skew": float(r_ex.skew()),
        "kurtosis_total": float(r_ex.kurtosis() + 3.0),
    }


def assert_no_rf_double_count(
    total_ret: pd.Series,
    rf_daily: pd.Series | float,
    *,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Assert funded (`is_excess_input=False`) and excess (`is_excess_input=True`) paths agree identically."""
    rf = _align_rf(rf_daily, total_ret.index)
    m_funded = compute_hygienic_metrics(total_ret, rf, is_excess_input=False)
    m_excess = compute_hygienic_metrics(total_ret - rf, rf, is_excess_input=True)

    diff_sr = abs(m_funded["sharpe_ex_rf"] - m_excess["sharpe_ex_rf"])
    diff_rov = abs(m_funded["ret_over_vol_rf0"] - m_excess["ret_over_vol_rf0"])
    if diff_sr > tol or diff_rov > tol:
        raise AccountingInvariantError(
            f"Risk-free double-deduction invariant failed: diff_sr={diff_sr:.3e}, diff_rov={diff_rov:.3e}."
        )
    return {
        "sharpe_ex_rf": m_funded["sharpe_ex_rf"],
        "ret_over_vol_rf0": m_funded["ret_over_vol_rf0"],
        "diff_sharpe_ex_rf": diff_sr,
        "diff_ret_over_vol_rf0": diff_rov,
    }
