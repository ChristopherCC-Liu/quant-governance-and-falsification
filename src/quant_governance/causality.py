"""Strict Causality Verification Harness & Outside-Bar Lookahead Falsification Demo.

Implements two machine-checkable causality proofs at bit-level tolerance (`1e-12`):
1. `assert_prefix_invariant`: Verifies that truncating or adversarially mutating all
   bars strictly after cutoff `t_c` leaves all outputs at `<= t_c` unchanged.
2. `assert_future_subbar_mutation_invariant`: Generalized Future-Subbar-Mutation
   Invariance Test verifying that:
   - Mutating all subbars strictly after `entry_subbar_idx` cannot alter entry
     direction, entry time, entry price, or initial stop (or make the trade vanish).
   - Mutating all subbars strictly after `exit_subbar_idx` cannot alter exit time,
     exit price, or realized `net_r`.

Also provides a deterministic synthetic subbar benchmark contrasting:
- `simulate_buggy_outside_bar_oco`: Reproduces the 1-line outside-bar exclusion
  lookahead bug (`if (long_hit is None) == (short_hit is None): continue`) that
  silently deletes losing intrabar reversals, manufacturing phantom positive R
  from zero-drift synthetic bars (immediately caught by the mutation test).
- `simulate_causal_first_touch_oco`: Strictly causal chronological OCO first-touch
  execution (`tau_oco = min(tau_long, tau_short)`), which passes both causality gates
  and reveals true negative net expectancy under transaction friction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd


class LeakageError(RuntimeError):
    """Raised when a strategy, feature pipeline, or simulator violates temporal causality."""


def _mutate_future_ohlc(
    df_or_s: pd.DataFrame | pd.Series,
    mask_future: np.ndarray,
    *,
    seed: int = 202601,
) -> pd.DataFrame | pd.Series:
    """Return a copy with rows where `mask_future` is True replaced by OHLC-safe extreme shocks."""
    rng = np.random.default_rng(seed)
    n_fut = int(np.sum(mask_future))
    out = df_or_s.copy(deep=True)
    if n_fut == 0:
        return out

    if isinstance(out, pd.Series):
        vals = out.to_numpy(dtype=np.float64, copy=True)
        scale = float(np.nanstd(vals)) if np.isfinite(np.nanstd(vals)) and np.nanstd(vals) > 0 else 1.0
        shocks = rng.normal(loc=0.0, scale=15.0 * scale, size=n_fut) + 25.0 * scale
        vals[mask_future] = vals[mask_future] + shocks
        out.iloc[:] = vals
        return out

    cols_lower = {c.lower(): c for c in out.columns}
    has_ohlc = all(k in cols_lower for k in ("open", "high", "low", "close"))
    if has_ohlc:
        o_col, h_col, l_col, c_col = (
            cols_lower["open"],
            cols_lower["high"],
            cols_lower["low"],
            cols_lower["close"],
        )
        base_level = float(np.nanmedian(out[c_col].to_numpy(dtype=np.float64)))
        if not np.isfinite(base_level) or base_level <= 0:
            base_level = 100.0
        # Large alternating swings that stay strictly positive and OHLC-valid
        signs = np.where(np.arange(n_fut) % 2 == 0, 1.0, -1.0)
        amp = np.clip(0.18 + 0.05 * rng.random(n_fut), 0.10, 0.35)
        new_open = base_level * (1.0 + 0.10 * signs)
        new_close = np.maximum(base_level * (1.0 - amp * signs), 1e-4)
        wick = base_level * (0.08 + 0.04 * rng.random(n_fut))
        new_high = np.maximum(new_open, new_close) + wick
        new_low = np.maximum(np.minimum(new_open, new_close) - wick, 1e-6)

        pos = np.flatnonzero(mask_future)
        out.iloc[pos, out.columns.get_loc(o_col)] = new_open
        out.iloc[pos, out.columns.get_loc(h_col)] = new_high
        out.iloc[pos, out.columns.get_loc(l_col)] = new_low
        out.iloc[pos, out.columns.get_loc(c_col)] = new_close

    # Also perturb any other numeric non-identifier columns
    skip = {cols_lower[k] for k in ("open", "high", "low", "close") if k in cols_lower}
    skip.update({c for c in out.columns if c.lower().endswith("_id")})
    pos = np.flatnonzero(mask_future)
    for col in out.columns:
        if col in skip:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            arr = out[col].to_numpy(dtype=np.float64, copy=True)
            scale = float(np.nanstd(arr)) if np.isfinite(np.nanstd(arr)) and np.nanstd(arr) > 0 else 1.0
            arr[pos] = arr[pos] + rng.normal(0.0, 10.0 * scale, size=n_fut) + 5.0 * scale
            out[col] = arr
    return out


def _compare_prefix_outputs(
    full_out: pd.DataFrame | pd.Series,
    test_out: pd.DataFrame | pd.Series,
    cutoff: pd.Timestamp,
    *,
    mode: str,
    atol: float,
    rtol: float,
) -> float:
    """Compare outputs on index `<= cutoff` and raise `LeakageError` on any mismatch."""
    if type(full_out) is not type(test_out):
        raise LeakageError(
            f"Prefix-invariance ({mode}) at {cutoff}: output type changed "
            f"{type(full_out).__name__} -> {type(test_out).__name__}."
        )
    if not isinstance(full_out.index, pd.DatetimeIndex) or not isinstance(
        test_out.index, pd.DatetimeIndex
    ):
        raise TypeError("Prefix-invariance outputs must have a DatetimeIndex.")

    base_slice = full_out.loc[full_out.index <= cutoff]
    test_slice = test_out.loc[test_out.index <= cutoff]

    if not base_slice.index.equals(test_slice.index):
        raise LeakageError(
            f"Prefix-invariance ({mode}) at {cutoff}: output index <= cutoff diverged "
            f"(len {len(base_slice)} vs {len(test_slice)})."
        )

    if isinstance(base_slice, pd.Series):
        a = base_slice.to_numpy(dtype=np.float64)
        b = test_slice.to_numpy(dtype=np.float64)
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        if not np.array_equal(nan_a, nan_b):
            first_bad = int(np.flatnonzero(nan_a != nan_b)[0])
            raise LeakageError(
                f"Prefix-invariance ({mode}) at {cutoff}: NaN mask diverged at "
                f"{base_slice.index[first_bad]}."
            )
        valid = ~nan_a
        if not np.any(valid):
            return 0.0
        diffs = np.abs(a[valid] - b[valid])
        max_diff = float(np.max(diffs))
        if not np.allclose(a[valid], b[valid], atol=atol, rtol=rtol):
            bad_idx = int(np.flatnonzero(~np.isclose(a[valid], b[valid], atol=atol, rtol=rtol))[0])
            ts_bad = base_slice.index[np.flatnonzero(valid)[bad_idx]]
            raise LeakageError(
                f"Prefix-invariance ({mode}) violated at cutoff {cutoff}: "
                f"ts={ts_bad}, max_abs_diff={max_diff:.3e} > tol={atol:.3e}."
            )
        return max_diff

    # DataFrame comparison
    if list(base_slice.columns) != list(test_slice.columns):
        raise LeakageError(
            f"Prefix-invariance ({mode}) at {cutoff}: columns changed "
            f"{list(base_slice.columns)} -> {list(test_slice.columns)}."
        )
    worst = 0.0
    for col in base_slice.columns:
        col_diff = _compare_prefix_outputs(
            base_slice[col],
            test_slice[col],
            cutoff,
            mode=f"{mode}[{col}]",
            atol=atol,
            rtol=rtol,
        )
        worst = max(worst, col_diff)
    return worst


def assert_prefix_invariant(
    fn: Callable[[Any], pd.DataFrame | pd.Series],
    data: pd.DataFrame | pd.Series,
    cutoffs: Sequence[str | pd.Timestamp],
    *,
    mode: Literal["truncate", "mutate", "both"] = "both",
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Assert that `fn(data)` is strictly causal across all `cutoffs` (`truncate` and/or `mutate`).

    Raises `LeakageError` if future bars (`> cutoff`) influence any output at `<= cutoff`.
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("data must have a DatetimeIndex.")
    if len(cutoffs) == 0:
        raise ValueError("cutoffs must be non-empty.")

    full_out = fn(data.copy(deep=True))
    max_abs_diff = 0.0
    checked: list[dict[str, Any]] = []

    for i, raw_cut in enumerate(cutoffs):
        cut = pd.Timestamp(raw_cut)
        if data.index.tz is not None and cut.tzinfo is None:
            cut = cut.tz_localize(data.index.tz)
        elif data.index.tz is None and cut.tzinfo is not None:
            cut = cut.tz_convert("UTC").tz_localize(None)

        n_le = int(np.sum(data.index <= cut))
        n_gt = int(np.sum(data.index > cut))
        if n_le == 0 or n_gt == 0:
            raise ValueError(
                f"Cutoff {cut} must strictly split data (found {n_le} <= cutoff and {n_gt} > cutoff)."
            )

        rec: dict[str, Any] = {"cutoff": str(cut), "n_prefix": n_le, "n_future": n_gt}
        if mode in ("truncate", "both"):
            trunc_in = data.loc[data.index <= cut].copy(deep=True)
            trunc_out = fn(trunc_in)
            d_trunc = _compare_prefix_outputs(
                full_out, trunc_out, cut, mode="truncate", atol=atol, rtol=rtol
            )
            rec["truncate_max_diff"] = d_trunc
            max_abs_diff = max(max_abs_diff, d_trunc)

        if mode in ("mutate", "both"):
            mask_future = np.asarray(data.index > cut, dtype=bool)
            mut_in = _mutate_future_ohlc(data, mask_future, seed=202601 + i)
            mut_out = fn(mut_in)
            d_mut = _compare_prefix_outputs(
                full_out, mut_out, cut, mode="mutate", atol=atol, rtol=rtol
            )
            rec["mutate_max_diff"] = d_mut
            max_abs_diff = max(max_abs_diff, d_mut)

        checked.append(rec)

    return {
        "passed": True,
        "mode": mode,
        "tol": float(atol),
        "n_cutoffs": len(checked),
        "max_abs_diff": float(max_abs_diff),
        "cutoffs": checked,
    }


def _inject_adversarial_subbar_reversal(
    subbar_df: pd.DataFrame,
    pivot_pos: int,
    direction: int,
    *,
    seed: int,
) -> pd.DataFrame:
    """Keep `[0 .. pivot_pos]` bit-identical; inject extreme reversal shocks on `(pivot_pos, inf)`."""
    mut = subbar_df.copy(deep=True)
    n = len(mut)
    if pivot_pos + 1 >= n:
        return mut

    rng = np.random.default_rng(seed)
    fut_len = n - (pivot_pos + 1)
    ref_close = float(mut["close"].iloc[pivot_pos])
    # First future subbar whipsaws strongly against `direction` to trigger any opposite-side
    # intrabar lookahead bug (e.g. outside-bar exclusion), followed by chaotic swings.
    shock_pct = 0.08 * (-float(direction) if direction != 0 else -1.0)
    noise = rng.normal(0.0, 0.04, size=fut_len)
    noise[0] = shock_pct
    # Build positive OHLC path strictly after pivot_pos
    rel = np.clip(1.0 + np.cumsum(noise), 0.25, 4.0)
    new_close = ref_close * rel
    new_open = np.empty(fut_len, dtype=np.float64)
    new_open[0] = ref_close
    if fut_len > 1:
        new_open[1:] = new_close[:-1]
    wick = np.abs(ref_close * (0.03 + 0.02 * rng.random(fut_len)))
    # Ensure immediate opposite breakout spike on the very first subbar after pivot_pos
    if direction >= 0:
        new_low = np.maximum(np.minimum(new_open, new_close) - wick, 1e-6)
        new_low[0] = max(ref_close * 0.85, 1e-6)
        new_high = np.maximum(new_open, new_close) + wick
    else:
        new_high = np.maximum(new_open, new_close) + wick
        new_high[0] = ref_close * 1.15
        new_low = np.maximum(np.minimum(new_open, new_close) - wick, 1e-6)

    sl = slice(pivot_pos + 1, n)
    mut.iloc[sl, mut.columns.get_loc("open")] = new_open
    mut.iloc[sl, mut.columns.get_loc("high")] = new_high
    mut.iloc[sl, mut.columns.get_loc("low")] = new_low
    mut.iloc[sl, mut.columns.get_loc("close")] = new_close
    return mut


def assert_future_subbar_mutation_invariant(
    run_sim_fn: Callable[[pd.DataFrame], pd.DataFrame],
    subbar_df: pd.DataFrame,
    *,
    tol: float = 1e-12,
    max_trades_to_check: int = 20,
    seed: int = 202611,
) -> dict[str, Any]:
    """Future-Subbar-Mutation Invariance Test (machine-checkable temporal causality gate).

    For a deterministic spread of trades in `run_sim_fn(subbar_df)`:
    1. Post-entry check: preserves subbars `[0 .. entry_subbar_idx]` byte-identically and
       replaces `(entry_subbar_idx, inf)` with an adversarial reverse shock. Asserts the
       trade still occurs with identical `direction`, `entry_time`, `entry_price`, and
       `initial_stop` within `tol` (`1e-12`).
    2. Post-exit check: preserves subbars `[0 .. exit_subbar_idx]` byte-identically and
       mutates `(exit_subbar_idx, inf)`. Asserts `exit_time`, `exit_price`, and `net_r`
       match within `tol` (`1e-12`).

    Raises `LeakageError` on any violation.
    """
    required_cols = {
        "entry_subbar_idx",
        "exit_subbar_idx",
        "direction",
        "entry_time",
        "entry_price",
        "initial_stop",
        "exit_time",
        "exit_price",
        "net_r",
    }
    base_trades = run_sim_fn(subbar_df.copy(deep=True))
    if not isinstance(base_trades, pd.DataFrame):
        raise TypeError(f"run_sim_fn must return a pandas.DataFrame, got {type(base_trades).__name__}.")
    missing = required_cols - set(base_trades.columns)
    if missing:
        raise ValueError(f"Simulator output missing required columns: {sorted(missing)}")
    if len(base_trades) == 0:
        raise ValueError("Simulator produced 0 trades; cannot verify subbar causality.")

    n_trades = len(base_trades)
    if n_trades <= max_trades_to_check:
        sample_positions = list(range(n_trades))
    else:
        sample_positions = sorted(
            set(np.linspace(0, n_trades - 1, max_trades_to_check, dtype=int).tolist())
        )

    max_entry_diff = 0.0
    max_exit_diff = 0.0

    for k, pos in enumerate(sample_positions):
        row = base_trades.iloc[pos]
        entry_idx = int(row["entry_subbar_idx"])
        exit_idx = int(row["exit_subbar_idx"])
        direction = int(row["direction"])

        # 1. Post-entry mutation check
        mut_entry_df = _inject_adversarial_subbar_reversal(
            subbar_df, entry_idx, direction, seed=seed + 2 * k
        )
        mut_entry_trades = run_sim_fn(mut_entry_df)
        matched = mut_entry_trades.loc[mut_entry_trades["entry_subbar_idx"] == entry_idx]
        if len(matched) == 0:
            raise LeakageError(
                f"Post-entry future-subbar leakage detected at trade #{pos} "
                f"(entry_subbar_idx={entry_idx}, entry_time={row['entry_time']}): "
                "mutating subbars strictly AFTER entry caused the historical entry to vanish!"
            )
        m_row = matched.iloc[0]
        if int(m_row["direction"]) != direction:
            raise LeakageError(
                f"Post-entry leakage at trade #{pos}: direction flipped "
                f"{direction} -> {int(m_row['direction'])} after mutating future subbars."
            )
        if pd.Timestamp(m_row["entry_time"]) != pd.Timestamp(row["entry_time"]):
            raise LeakageError(
                f"Post-entry leakage at trade #{pos}: entry_time changed "
                f"{row['entry_time']} -> {m_row['entry_time']}."
            )
        for field in ("entry_price", "initial_stop"):
            diff = abs(float(m_row[field]) - float(row[field]))
            max_entry_diff = max(max_entry_diff, diff)
            if diff > tol:
                raise LeakageError(
                    f"Post-entry leakage at trade #{pos}: {field} shifted by {diff:.3e} > tol={tol:.3e}."
                )

        # 2. Post-exit mutation check
        mut_exit_df = _inject_adversarial_subbar_reversal(
            subbar_df, exit_idx, -direction, seed=seed + 2 * k + 1
        )
        mut_exit_trades = run_sim_fn(mut_exit_df)
        matched_ex = mut_exit_trades.loc[mut_exit_trades["entry_subbar_idx"] == entry_idx]
        if len(matched_ex) == 0:
            raise LeakageError(
                f"Post-exit future-subbar leakage detected at trade #{pos} "
                f"(exit_subbar_idx={exit_idx}): trade disappeared after mutating post-exit subbars."
            )
        ex_row = matched_ex.iloc[0]
        if pd.Timestamp(ex_row["exit_time"]) != pd.Timestamp(row["exit_time"]):
            raise LeakageError(
                f"Post-exit leakage at trade #{pos}: exit_time changed "
                f"{row['exit_time']} -> {ex_row['exit_time']}."
            )
        for field in ("exit_price", "net_r"):
            diff = abs(float(ex_row[field]) - float(row[field]))
            max_exit_diff = max(max_exit_diff, diff)
            if diff > tol:
                raise LeakageError(
                    f"Post-exit leakage at trade #{pos}: {field} shifted by {diff:.3e} > tol={tol:.3e}."
                )

    return {
        "passed": True,
        "tol": float(tol),
        "n_trades_total": int(n_trades),
        "n_trades_checked": len(sample_positions),
        "max_entry_diff": float(max_entry_diff),
        "max_exit_diff": float(max_exit_diff),
    }


# ---------------------------------------------------------------------------
# Synthetic Subbar Generator & Contrasting Buggy vs. Causal OCO Simulators
# ---------------------------------------------------------------------------


def generate_synthetic_subbar_bars(
    n_coarse_bars: int = 360,
    subbars_per_bar: int = 12,
    *,
    seed: int = 202604,
    base_price: float = 2000.0,
    step_vol: float = 0.0012,
) -> pd.DataFrame:
    """Generate a deterministic zero-drift symmetric subbar OHLC series grouped into coarse bars."""
    if n_coarse_bars < 10:
        raise ValueError("n_coarse_bars must be >= 10.")
    if subbars_per_bar < 4:
        raise ValueError("subbars_per_bar must be >= 4.")

    total_subbars = n_coarse_bars * subbars_per_bar
    rng = np.random.default_rng(seed)

    # Zero-drift symmetric returns with realistic intrabar wicks
    rets = rng.normal(0.0, step_vol, size=total_subbars)
    closes = base_price * np.cumprod(1.0 + rets)
    opens = np.empty(total_subbars, dtype=np.float64)
    opens[0] = base_price
    opens[1:] = closes[:-1]

    up_wick = np.abs(rng.normal(0.0, 0.55 * step_vol, size=total_subbars)) * opens
    dn_wick = np.abs(rng.normal(0.0, 0.55 * step_vol, size=total_subbars)) * opens
    highs = np.maximum(opens, closes) + up_wick
    lows = np.maximum(np.minimum(opens, closes) - dn_wick, 1e-6)

    idx = pd.date_range("2024-01-02 00:00:00", periods=total_subbars, freq="5min", tz="UTC")
    coarse_bar_id = np.repeat(np.arange(n_coarse_bars, dtype=np.int64), subbars_per_bar)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "coarse_bar_id": coarse_bar_id,
        },
        index=idx,
    )


def _find_first_touch(
    highs: np.ndarray,
    lows: np.ndarray,
    level: float,
    side: int,
) -> int | None:
    """Return first local subbar offset where price crosses `level` (`+1` high>=lvl, `-1` low<=lvl)."""
    if side > 0:
        hits = np.flatnonzero(highs >= level)
    else:
        hits = np.flatnonzero(lows <= level)
    return int(hits[0]) if len(hits) > 0 else None


def _run_oco_breakout_core(
    subbar_df: pd.DataFrame,
    *,
    exclude_outside_bars_bug: bool,
    tp_r: float = 1.5,
    cost_r: float = 0.02,
    max_hold_coarse_bars: int = 2,
) -> pd.DataFrame:
    """Shared breakout-OCO engine differing ONLY by the 1-line outside-bar exclusion bug.

    For each completed coarse bar `b`:
    - Signal range is `[L_b, H_b]` (from bar `b` only).
    - During coarse bar `b + 1`, OCO stop-entry orders rest at `H_b` (long) and `L_b` (short),
      with initial stop at the opposite extreme of bar `b` (`risk = H_b - L_b`).
    - When `exclude_outside_bars_bug=True`, reproduces the lookahead filter:
          if (long_hit is None) == (short_hit is None): continue
      which skips every bar where BOTH `H_b` and `L_b` are touched during bar `b + 1`,
      illegally peeking ahead past `entry_subbar_idx` to delete losing reversals.
    - When `exclude_outside_bars_bug=False`, takes the strict chronological first touch
      `tau_oco = min(tau_long, tau_short)` and manages exits strictly subbar-by-subbar.
    """
    opens = subbar_df["open"].to_numpy(dtype=np.float64)
    highs = subbar_df["high"].to_numpy(dtype=np.float64)
    lows = subbar_df["low"].to_numpy(dtype=np.float64)
    closes = subbar_df["close"].to_numpy(dtype=np.float64)
    cids = subbar_df["coarse_bar_id"].to_numpy(dtype=np.int64)
    times = subbar_df.index

    unique_bars, starts, counts = np.unique(cids, return_index=True, return_counts=True)
    n_bars = len(unique_bars)
    trades: list[dict[str, Any]] = []
    busy_until_subbar = -1

    for b in range(n_bars - 1):
        s_sig = int(starts[b])
        e_sig = s_sig + int(counts[b])
        s_nxt = int(starts[b + 1])
        e_nxt = s_nxt + int(counts[b + 1])

        if s_nxt <= busy_until_subbar:
            continue

        sig_high = float(np.max(highs[s_sig:e_sig]))
        sig_low = float(np.min(lows[s_sig:e_sig]))
        risk = sig_high - sig_low
        if risk <= 1e-9:
            continue

        nxt_h = highs[s_nxt:e_nxt]
        nxt_l = lows[s_nxt:e_nxt]
        long_hit = _find_first_touch(nxt_h, nxt_l, sig_high, +1)
        short_hit = _find_first_touch(nxt_h, nxt_l, sig_low, -1)

        if exclude_outside_bars_bug:
            # THE 1-LINE LOOKAHEAD BUG: drops bars where both boundaries were hit
            # anywhere inside bar b+1, peeking past the first touch to erase reversals!
            if (long_hit is None) == (short_hit is None):
                continue
            if long_hit is not None:
                direction = +1
                local_entry = long_hit
                entry_price = max(sig_high, float(opens[s_nxt + local_entry]))
                stop_price = sig_low
            else:
                direction = -1
                local_entry = int(short_hit)  # type: ignore[arg-type]
                entry_price = min(sig_low, float(opens[s_nxt + local_entry]))
                stop_price = sig_high
        else:
            if long_hit is None and short_hit is None:
                continue
            if long_hit is not None and (short_hit is None or long_hit <= short_hit):
                direction = +1
                local_entry = long_hit
                entry_price = max(sig_high, float(opens[s_nxt + local_entry]))
                stop_price = sig_low
            else:
                direction = -1
                local_entry = int(short_hit)  # type: ignore[arg-type]
                entry_price = min(sig_low, float(opens[s_nxt + local_entry]))
                stop_price = sig_high

        entry_idx = s_nxt + local_entry
        eff_risk = abs(entry_price - stop_price)
        if eff_risk <= 1e-9:
            continue
        tp_price = entry_price + direction * tp_r * eff_risk

        # Max exit subbar boundary (strictly causal scan from entry_idx + 1 onward)
        end_bar = min(b + max_hold_coarse_bars, n_bars - 1)
        max_exit_idx = int(starts[end_bar]) + int(counts[end_bar]) - 1
        if entry_idx >= max_exit_idx:
            continue

        exit_idx = max_exit_idx
        exit_price = float(closes[max_exit_idx])
        exit_reason = "time_stop"

        # Conservative intrabar check on subsequent subbars only (no peeking ahead)
        for u in range(entry_idx + 1, max_exit_idx + 1):
            if direction > 0:
                hit_sl = lows[u] <= stop_price
                hit_tp = highs[u] >= tp_price
                if hit_sl:
                    exit_idx = u
                    exit_price = min(stop_price, float(opens[u]))
                    exit_reason = "stop_loss"
                    break
                if hit_tp:
                    exit_idx = u
                    exit_price = max(tp_price, float(opens[u]))
                    exit_reason = "take_profit"
                    break
            else:
                hit_sl = highs[u] >= stop_price
                hit_tp = lows[u] <= tp_price
                if hit_sl:
                    exit_idx = u
                    exit_price = max(stop_price, float(opens[u]))
                    exit_reason = "stop_loss"
                    break
                if hit_tp:
                    exit_idx = u
                    exit_price = min(tp_price, float(opens[u]))
                    exit_reason = "take_profit"
                    break

        gross_r = direction * (exit_price - entry_price) / eff_risk
        net_r = gross_r - cost_r
        trades.append(
            {
                "trade_id": len(trades) + 1,
                "signal_coarse_bar": int(unique_bars[b]),
                "entry_subbar_idx": int(entry_idx),
                "exit_subbar_idx": int(exit_idx),
                "direction": int(direction),
                "entry_time": times[entry_idx],
                "entry_price": float(entry_price),
                "initial_stop": float(stop_price),
                "exit_time": times[exit_idx],
                "exit_price": float(exit_price),
                "exit_reason": exit_reason,
                "gross_r": float(gross_r),
                "net_r": float(net_r),
            }
        )
        busy_until_subbar = exit_idx

    return pd.DataFrame(trades)


def simulate_buggy_outside_bar_oco(
    subbar_df: pd.DataFrame,
    *,
    tp_r: float = 1.5,
    cost_r: float = 0.02,
    max_hold_coarse_bars: int = 2,
) -> pd.DataFrame:
    """Deliberately buggy OCO breakout simulator with 1-line outside-bar lookahead exclusion."""
    return _run_oco_breakout_core(
        subbar_df,
        exclude_outside_bars_bug=True,
        tp_r=tp_r,
        cost_r=cost_r,
        max_hold_coarse_bars=max_hold_coarse_bars,
    )


def simulate_causal_first_touch_oco(
    subbar_df: pd.DataFrame,
    *,
    tp_r: float = 1.5,
    cost_r: float = 0.02,
    max_hold_coarse_bars: int = 2,
) -> pd.DataFrame:
    """Strictly causal OCO first-touch breakout simulator passing subbar mutation invariance."""
    return _run_oco_breakout_core(
        subbar_df,
        exclude_outside_bars_bug=False,
        tp_r=tp_r,
        cost_r=cost_r,
        max_hold_coarse_bars=max_hold_coarse_bars,
    )
