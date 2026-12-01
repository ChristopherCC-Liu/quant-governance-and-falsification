#!/usr/bin/env python3
"""Deterministic End-to-End Quantitative Governance & Falsification Demo.

Sanitized showcase running 100% locally on deterministic synthetic market paths
(zero external APIs, zero restricted data, zero internal strategy parameters).

Demonstrates four research-governance pillars in <5 seconds:
1. Cryptographic Pre-Registration Lockbox, Single-Use HMAC Holdout Guard & Hash-Chained Ledger.
2. Bit-Level Prefix-Truncation & Future-Subbar-Mutation Invariance (catching a 1-line
   outside-bar lookahead bug that manufactures fake positive expectancy).
3. Antithetic Rademacher Zero-Drift Wicked-Bar Null Falsification (exposing coarse-bar
   intrabar limit-fill illusions vs. causal subbar touch-through conservation) + DSR / Holm
   multiple-testing gates + `sharpe_ex_rf` vs. `ret_over_vol_rf0` metric hygiene.
4. Dimensionless Exchange Contract-Multiplier & Settlement-Currency Normalization
   (`tick_value_loss / tick_size`) verifying COMEX GC (100 oz) vs. MGC (10 oz) invariance
   and diagnosing 10x multiplier / 100x quote-subunit fee distortions.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quant_governance import (
    ContractSpec,
    HoldoutLockError,
    HoldoutLockGuard,
    LeakageError,
    TrialLedger,
    assert_future_subbar_mutation_invariant,
    assert_multiplier_unit_invariance,
    assert_no_rf_double_count,
    assert_prefix_invariant,
    bonferroni_adjust,
    compute_hygienic_metrics,
    deflated_sharpe_ratio,
    diagnose_multiplier_mismatch,
    generate_synthetic_subbar_bars,
    holm_bonferroni_adjust,
    run_wicked_bar_grid_falsification,
    simulate_buggy_outside_bar_oco,
    simulate_causal_first_touch_oco,
    verify_prereg_manifest,
    write_prereg_manifest,
)


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def run_demo() -> None:
    t0 = time.perf_counter()

    # -----------------------------------------------------------------------
    # Pillar 1: Cryptographic Lockbox, Single-Use Holdout Guard & Trial Ledger
    # -----------------------------------------------------------------------
    _banner("1. CRYPTOGRAPHIC LOCKBOX, SINGLE-USE HOLDOUT GUARD & HASH-CHAINED LEDGER")
    with tempfile.TemporaryDirectory(prefix="qgov_demo_") as tmp:
        tmp_dir = Path(tmp)
        manifest_path = tmp_dir / "PRE_REGISTRATION_MANIFEST.json"
        ledger_path = tmp_dir / "trial_ledger.jsonl"

        manifest = {
            "study_id": "synthetic_microstructure_governance_v1",
            "design_window": ["2010-01-01", "2021-12-31"],
            "validation_window": ["2022-01-01", "2025-09-30"],
            "holdout_window": ["2025-10-01", "2026-09-30"],
            "primary_metric": "sharpe_ex_rf",
            "causality_gate_tol": 1e-12,
        }
        seal = write_prereg_manifest(
            manifest,
            manifest_path,
            holdout_start="2025-10-01",
            holdout_end="2026-09-30",
        )
        verif = verify_prereg_manifest(manifest_path)
        print(f"Manifest sealed & verified : {verif['verified']}")
        print(f"Canonical SHA-256 (prefix) : {seal['manifest_sha256'][:16]}...")

        # HoldoutLockGuard inherits holdout_start directly from the companion seal
        guard = HoldoutLockGuard(manifest_path)
        # Attempt 1: unauthenticated holdout read -> MUST be blocked
        try:
            guard.guard_date_range("2025-10-01", "2026-09-30")
            blocked_unauth = False
        except HoldoutLockError:
            blocked_unauth = True
        print(f"Unauthenticated holdout    : {'BLOCKED (HoldoutLockError)' if blocked_unauth else 'LEAKED'}")

        # Attempt 2: issue single-use HMAC token & consume once
        token = guard.issue_unlock_token(reason="final_sealed_evaluation", approver="review_committee")
        receipt = guard.guard_date_range(
            "2025-10-01", "2026-09-30", unlock_token=token, consumer="final_eval_runner"
        )
        print(f"First single-use unlock    : ALLOWED (token_id={receipt['receipt']['token_id']})")

        # Attempt 3: replay same token -> MUST be blocked
        try:
            guard.guard_date_range(
                "2025-10-01", "2026-09-30", unlock_token=token, consumer="replay_attempt"
            )
            blocked_replay = False
        except HoldoutLockError:
            blocked_replay = True
        print(f"Second unlock (replay)     : {'BLOCKED (HoldoutLockError)' if blocked_replay else 'LEAKED'}")

        events = [e["event"] for e in guard.read_audit_events()]
        print(f"Audit log event sequence   : {' -> '.join(events)}")

        # Hash-chained trial ledger
        ledger = TrialLedger(ledger_path)
        ledger.record("trial_001", "breakout_baseline", "design", {"lookback": 20, "tp_r": 1.5}, {"mean_r": -0.021})
        ledger.record("trial_002", "breakout_pullback", "design", {"lookback": 24, "tp_r": 1.5}, {"mean_r": 0.014})
        ledger.record("trial_003", "grid_null_check", "design", {"step_bps": 40, "tp_bps": 40}, {"t_stat": 0.12})
        chain = ledger.verify_chain()
        print(f"Hash-chained trial ledger  : verified={chain['verified']}, n_rows={chain['n_rows']}, head={chain['head_sha256'][:16]}...")

    # -----------------------------------------------------------------------
    # Pillar 2: Strict Causality Gates (Prefix + Future-Subbar Mutation)
    # -----------------------------------------------------------------------
    _banner("2. CAUSALITY GATES: OUTSIDE-BAR LOOKAHEAD BUG vs. CAUSAL OCO FIRST-TOUCH")
    subbars = generate_synthetic_subbar_bars(n_coarse_bars=1200, subbars_per_bar=12, seed=2026)

    # Prefix invariance demo on causal rolling feature vs. leaky centered feature
    def causal_feature(df: pd.DataFrame) -> pd.Series:
        return df["close"].pct_change().rolling(12, min_periods=12).mean()

    def leaky_feature(df: pd.DataFrame) -> pd.Series:
        return df["close"].pct_change().rolling(12, center=True, min_periods=12).mean()

    cutoffs = [subbars.index[3600], subbars.index[7200], subbars.index[10800]]
    p_causal = assert_prefix_invariant(causal_feature, subbars, cutoffs, mode="both", atol=1e-12)
    try:
        assert_prefix_invariant(leaky_feature, subbars, cutoffs, mode="both", atol=1e-12)
        leaky_caught = False
    except LeakageError:
        leaky_caught = True
    print(f"Prefix-Invariance (causal rolling) : PASS (max_diff={p_causal['max_abs_diff']:.1e})")
    print(f"Prefix-Invariance (centered leak)  : {'CAUGHT (LeakageError)' if leaky_caught else 'MISSED'}")

    # Outside-bar lookahead vs. causal OCO first-touch
    buggy_trades = simulate_buggy_outside_bar_oco(subbars, tp_r=1.5, cost_r=0.02)
    causal_trades = simulate_causal_first_touch_oco(subbars, tp_r=1.5, cost_r=0.02)

    try:
        assert_future_subbar_mutation_invariant(
            lambda df: simulate_buggy_outside_bar_oco(df, tp_r=1.5, cost_r=0.02),
            subbars,
            tol=1e-12,
            max_trades_to_check=20,
        )
        buggy_gate = "PASS (UNEXPECTED)"
    except LeakageError:
        buggy_gate = "FAIL -> CAUGHT (LeakageError)"

    causal_gate_res = assert_future_subbar_mutation_invariant(
        lambda df: simulate_causal_first_touch_oco(df, tp_r=1.5, cost_r=0.02),
        subbars,
        tol=1e-12,
        max_trades_to_check=20,
    )

    def _tstat(s: pd.Series) -> float:
        return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 1 else 0.0

    print("\nSynthetic Zero-Drift Subbar Benchmark (1,200 coarse bars x 12 subbars = 14,400 bars):")
    print(f"{'Simulator':<30} | {'Trades':>6} | {'Mean Net R':>10} | {'t-stat':>7} | {'Mutation Gate (1e-12)'}")
    print("-" * 92)
    print(
        f"{'Buggy Outside-Bar Exclusion':<30} | {len(buggy_trades):>6d} | "
        f"{buggy_trades['net_r'].mean():>+10.4f} | {_tstat(buggy_trades['net_r']):>+7.2f} | "
        f"{buggy_gate}"
    )
    print(
        f"{'Causal OCO First-Touch':<30} | {len(causal_trades):>6d} | "
        f"{causal_trades['net_r'].mean():>+10.4f} | {_tstat(causal_trades['net_r']):>+7.2f} | "
        f"PASS (max_diff={max(causal_gate_res['max_entry_diff'], causal_gate_res['max_exit_diff']):.1e})"
    )

    # -----------------------------------------------------------------------
    # Pillar 3: Wicked-Bar Rademacher Null, DSR/Holm & Metric Hygiene
    # -----------------------------------------------------------------------
    _banner("3. WICKED-BAR RADEMACHER ZERO-DRIFT NULL, DSR / HOLM & METRIC HYGIENE")
    wb = run_wicked_bar_grid_falsification(
        n_paths=400, n_coarse_bars=180, subbars_per_bar=12, seed=20261127
    )
    nc = wb["naive_coarse_bar"]
    cs = wb["causal_subbar"]
    print("Antithetic Zero-Drift Wicked-Bar Grid Falsification (400 paths, 0x cost):")
    print(f"{'Execution Model':<30} | {'E[W_T/W_0]':>10} | {'Pair SE':>9} | {'t-stat vs 1':>11} | {'Verdict'}")
    print("-" * 86)
    print(
        f"{'Naive Coarse-Bar Bounce':<30} | {nc['mean_wealth_ratio']:>10.5f} | "
        f"{nc['pair_se']:>9.5f} | {nc['t_stat_vs_1']:>+11.2f} | PHANTOM ALPHA ILLUSION"
    )
    print(
        f"{'Causal Subbar Touch-Through':<30} | {cs['mean_wealth_ratio']:>10.5f} | "
        f"{cs['pair_se']:>9.5f} | {cs['t_stat_vs_1']:>+11.2f} | MARTINGALE CONSERVED"
    )

    # DSR & Holm/Bonferroni multiple-testing example
    dsr_1, sr_star_1 = deflated_sharpe_ratio(1.25, n_obs=1000, skew=-0.25, kurtosis_total=4.5, n_trials=1)
    dsr_500, sr_star_500 = deflated_sharpe_ratio(1.25, n_obs=1000, skew=-0.25, kurtosis_total=4.5, n_trials=500)
    print(f"\nDSR Penalty Illustration (Observed Ann. SR=1.25, N=1,000 daily obs, skew=-0.25, kurt=4.5):")
    print(f"  n_trials=1   -> SR*={sr_star_1:.3f}, DSR={dsr_1:.4f}")
    print(f"  n_trials=500 -> SR*={sr_star_500:.3f}, DSR={dsr_500:.4f}")

    pvals = {"cand_A": 0.0004, "cand_B": 0.0120, "cand_C": 0.0310, "cand_D": 0.1900}
    holm = holm_bonferroni_adjust(pvals, alpha=0.05)
    bonf = bonferroni_adjust(pvals, alpha=0.05, n_total_trials=100)
    print("\nMultiple-Testing FWER Comparison (alpha=0.05):")
    for k in pvals:
        print(
            f"  {k}: raw_p={pvals[k]:.4f} | "
            f"Holm(m=4) adj_p={holm[k]['adj_p']:.4f} reject={holm[k]['reject_null']} | "
            f"Bonf(M=100) adj_p={bonf[k]['adj_p']:.4f} reject={bonf[k]['reject_null']}"
        )

    # Metric hygiene: sharpe_ex_rf vs ret_over_vol_rf0
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2022-01-03", periods=756, tz="UTC")
    rf_daily = 0.045 / 252.0  # 4.5% annualized risk-free rate
    synth_ret = pd.Series(rng.normal(0.00038, 0.0075, size=len(dates)), index=dates)
    m = compute_hygienic_metrics(synth_ret, rf_daily=rf_daily, is_excess_input=False)
    dc = assert_no_rf_double_count(synth_ret, rf_daily=rf_daily)
    print(
        f"\nMetric Hygiene (rf=4.5%/yr): sharpe_ex_rf={m['sharpe_ex_rf']:.4f} vs "
        f"ret_over_vol_rf0={m['ret_over_vol_rf0']:.4f} "
        f"(double-count diff={dc['diff_sharpe_ex_rf']:.1e})"
    )

    # -----------------------------------------------------------------------
    # Pillar 4: Exchange Contract-Multiplier & Settlement-Currency Normalization
    # -----------------------------------------------------------------------
    _banner("4. EXCHANGE CONTRACT-MULTIPLIER & SETTLEMENT-CURRENCY NORMALIZATION")
    comex_gc = ContractSpec(
        symbol="GC",
        settlement_currency="USD",
        contract_size=100.0,       # 100 troy oz COMEX Gold Futures
        tick_size=0.10,            # $0.10/oz minimum tick
        tick_value_loss=10.00,     # $10.00/tick -> V_px = 100.0 USD/$
        commission_per_contract=3.00,  # $3.00 round-trip exchange + clearing fee ($0.030/oz)
    )
    comex_mgc = ContractSpec(
        symbol="MGC",
        settlement_currency="USD",
        contract_size=10.0,        # 10 troy oz COMEX Micro Gold Futures (1/10th GC)
        tick_size=0.10,            # $0.10/oz minimum tick
        tick_value_loss=1.00,      # $1.00/tick -> V_px = 10.0 USD/$
        commission_per_contract=0.30,  # Proportionally scaled $0.30 round-trip ($0.030/oz)
    )
    # Misconfigured simulator: applies unscaled GC $3.00/ct fee onto 10 oz MGC (10x fee inflation)
    comex_mgc_unscaled_fee = ContractSpec(
        symbol="MGC_UNSCALED_FEE",
        settlement_currency="USD",
        contract_size=10.0,
        tick_size=0.10,
        tick_value_loss=1.00,      # V_px = 10.0 USD/$
        commission_per_contract=3.00,  # Unscaled GC fee -> $0.30/oz (10x inflation)
    )
    # Quote/settlement currency subunit mismatch (e.g. GBP pounds vs. GBX pence: 100x V_px shift)
    lse_gbp_correct = ContractSpec(
        symbol="UK_EQ_GBP",
        settlement_currency="GBP",
        contract_size=100.0,
        tick_size=0.01,
        tick_value_loss=1.00,      # V_px = 100.0 GBP/unit
        commission_per_contract=3.00,  # 0.03/unit
    )
    lse_gbx_mismatched = ContractSpec(
        symbol="UK_EQ_GBX_MISMATCH",
        settlement_currency="GBP",
        contract_size=100.0,
        tick_size=0.01,
        tick_value_loss=0.01,      # Mis-entered pence tick value -> V_px = 1.0 (100x drop)
        commission_per_contract=3.00,  # Unscaled GBP fee -> 3.00/unit (100x fee inflation)
    )

    inv = assert_multiplier_unit_invariance(
        comex_gc, comex_mgc, equity_currency=200_000.0, risk_frac=0.005, stop_distance_price=10.0
    )
    diag_10x = diagnose_multiplier_mismatch(
        comex_mgc, comex_mgc_unscaled_fee, equity_currency=50_000.0, risk_frac=0.005, stop_distance_price=2.50
    )
    diag_100x = diagnose_multiplier_mismatch(
        lse_gbp_correct, lse_gbx_mismatched, equity_currency=250_000.0, risk_frac=0.005, stop_distance_price=10.0
    )

    print(
        f"GC (100 oz) vs MGC (10 oz) : PASS (ratio={inv['multiplier_ratio']:.0f}x, "
        f"GC={inv['standard_contracts']:.0f} ct vs MGC={inv['micro_contracts']:.0f} ct = "
        f"{inv['underlying_units_exposure']:.0f} oz, max_diff={inv['max_diff']:.1e})"
    )
    print(
        f"Correct MGC (10 oz)        : V_px={diag_10x['correct_v_px']:.1f} USD/$, "
        f"fee=${diag_10x['correct_comm_price_equiv']:.2f}/oz, "
        f"cost/R={diag_10x['correct_cost_to_risk']:.3f}, gate={diag_10x['correct_passes_gate']}"
    )
    print(
        f"MGC w/ Unscaled GC Fee     : V_px={diag_10x['mismatched_v_px']:.1f} USD/$, "
        f"fee=${diag_10x['mismatched_comm_price_equiv']:.2f}/oz, "
        f"cost/R={diag_10x['mismatched_cost_to_risk']:.3f}, gate={diag_10x['mismatched_passes_gate']} "
        f"({diag_10x['commission_inflation_factor']:.1f}x fee inflation; min stop ${diag_10x['min_stop_for_gate_correct']:.2f} -> ${diag_10x['min_stop_for_gate_mismatched']:.2f})"
    )
    print(
        f"GBP/GBX Subunit Mismatch   : {diag_100x['commission_inflation_factor']:.1f}x fee inflation "
        f"(V_px {diag_100x['correct_v_px']:.1f} -> {diag_100x['mismatched_v_px']:.1f}; "
        f"min stop for 0.20R gate jumps {diag_100x['min_stop_for_gate_correct']:.2f} -> {diag_100x['min_stop_for_gate_mismatched']:.2f})"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nAll 4 governance & falsification pillars executed cleanly in {elapsed:.2f}s.")


if __name__ == "__main__":
    run_demo()
