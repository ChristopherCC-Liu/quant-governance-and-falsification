"""Comprehensive unit test suite for `quant_governance` (21 test cases)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quant_governance import (
    ContractSpec,
    DimensionalMismatchError,
    HoldoutLockError,
    HoldoutLockGuard,
    HoldoutUnlockToken,
    LeakageError,
    TrialLedger,
    assert_future_subbar_mutation_invariant,
    assert_multiplier_unit_invariance,
    assert_no_rf_double_count,
    assert_prefix_invariant,
    bonferroni_adjust,
    canonical_sha256,
    compute_hygienic_metrics,
    deflated_sharpe_ratio,
    diagnose_multiplier_mismatch,
    generate_synthetic_subbar_bars,
    generate_wicked_rademacher_ohlc,
    holm_bonferroni_adjust,
    run_wicked_bar_grid_falsification,
    simulate_buggy_outside_bar_oco,
    simulate_causal_first_touch_oco,
    size_position_by_risk,
    strict_slice_non_holdout,
    value_per_price_unit,
    verify_prereg_manifest,
    write_prereg_manifest,
)


class TestLockboxAndTrialLedger(unittest.TestCase):
    def test_01_manifest_seal_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            write_prereg_manifest({"study": "alpha_v1", "threshold": 0.05}, mpath)
            res = verify_prereg_manifest(mpath)
            self.assertTrue(res["verified"])
            self.assertEqual(len(res["manifest_sha256"]), 64)

            # Tamper with manifest payload -> verify must raise ValueError
            tampered = json.loads(mpath.read_text(encoding="utf-8"))
            tampered["threshold"] = 0.25
            mpath.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_prereg_manifest(mpath)

    def test_02_canonical_sha256_rejects_nonfinite_and_is_key_order_invariant(self) -> None:
        h1 = canonical_sha256({"b": 2, "a": [1, 2.5]})
        h2 = canonical_sha256({"a": [1, 2.5], "b": 2})
        self.assertEqual(h1, h2)
        with self.assertRaises(ValueError):
            canonical_sha256({"bad": float("nan")})

    def test_03_holdout_guard_blocks_unauthenticated_access_and_allows_non_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            write_prereg_manifest({"study": "lockbox"}, mpath, holdout_start="2025-10-01")
            guard = HoldoutLockGuard(mpath, holdout_start="2025-10-01")

            ok = guard.guard_date_range("2020-01-01", "2025-09-30")
            self.assertTrue(ok["allowed"])
            self.assertFalse(ok["touches_holdout"])

            with self.assertRaises(HoldoutLockError):
                guard.guard_date_range("2025-09-01", "2025-10-15")

            # DataFrame guard & strict_slice_non_holdout
            idx = pd.date_range("2025-09-28", periods=6, freq="D", tz="UTC")
            df = pd.DataFrame({"close": np.arange(6, dtype=float)}, index=idx)
            with self.assertRaises(HoldoutLockError):
                guard.guard_dataframe(df)

            sliced = strict_slice_non_holdout(df, holdout_start="2025-10-01")
            self.assertLess(sliced.index.max(), pd.Timestamp("2025-10-01", tz="UTC"))
            self.assertTrue(guard.guard_dataframe(sliced)["allowed"])

    def test_04_holdout_single_use_hmac_token_issue_consume_and_replay_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            write_prereg_manifest({"study": "single_use"}, mpath, holdout_start="2025-10-01")
            guard = HoldoutLockGuard(mpath, holdout_start="2025-10-01")

            tok = guard.issue_unlock_token(reason="final_holdout_eval", approver="auditor")
            receipt = guard.guard_date_range(
                "2025-10-01", "2026-03-01", unlock_token=tok, consumer="runner_1"
            )
            self.assertTrue(receipt["token_consumed"])
            self.assertEqual(receipt["receipt"]["token_id"], tok.token_id)

            # Replay must raise HoldoutLockError
            with self.assertRaises(HoldoutLockError):
                guard.consume_unlock_token(tok, consumer="runner_2")

            events = [e["event"] for e in guard.read_audit_events()]
            self.assertEqual(events, ["ISSUE", "CONSUME", "DENY"])

    def test_05_holdout_guard_rejects_forged_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            write_prereg_manifest({"study": "forge_test"}, mpath, holdout_start="2025-10-01")
            guard = HoldoutLockGuard(mpath, holdout_start="2025-10-01")

            tok = guard.issue_unlock_token(reason="legit", approver="lead")
            forged = HoldoutUnlockToken(
                token_id=tok.token_id,
                manifest_sha256=tok.manifest_sha256,
                nonce=tok.nonce,
                reason=tok.reason,
                approver=tok.approver,
                issued_utc=tok.issued_utc,
                signature_sha256="0" * 64,
            )
            with self.assertRaises(HoldoutLockError):
                guard.consume_unlock_token(forged, consumer="attacker")

    def test_06_trial_ledger_hash_chain_idempotency_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lpath = Path(tmp) / "ledger.jsonl"
            ledger = TrialLedger(lpath)

            r1 = ledger.record("exp_01", "breakout", "design", {"k": 10}, {"sr": 0.4})
            r2 = ledger.record("exp_02", "breakout", "design", {"k": 20}, {"sr": 0.6})
            self.assertEqual(r1["prev_row_sha256"], TrialLedger.GENESIS_HASH)
            self.assertEqual(r2["prev_row_sha256"], r1["row_sha256"])
            self.assertEqual(ledger.count(), 2)

            # Idempotent re-record allowed
            r1_dup = ledger.record("exp_01", "breakout", "design", {"k": 10}, {"sr": 0.4})
            self.assertEqual(r1_dup["row_sha256"], r1["row_sha256"])
            self.assertEqual(ledger.count(), 2)

            # Parameter drift under same experiment_id rejected
            with self.assertRaises(ValueError):
                ledger.record("exp_01", "breakout", "design", {"k": 999}, {"sr": 1.9})

            # Historical tamper breaks chain verification
            lines = lpath.read_text(encoding="utf-8").splitlines()
            row0 = json.loads(lines[0])
            row0["metrics"]["sr"] = 9.9
            lines[0] = json.dumps(row0, sort_keys=True, separators=(",", ":"))
            lpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ledger.verify_chain()

    def test_21_holdout_guard_inherits_holdout_start_from_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            write_prereg_manifest(
                {"study": "custom_holdout"},
                mpath,
                holdout_start="2024-07-01",
                holdout_end="2025-06-30",
            )
            guard = HoldoutLockGuard(mpath)
            self.assertEqual(guard.holdout_start, "2024-07-01")
            with self.assertRaises(HoldoutLockError):
                guard.guard_date_range("2024-06-01", "2024-07-15")


class TestCausalityHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.subbars = generate_synthetic_subbar_bars(n_coarse_bars=260, subbars_per_bar=12, seed=202604)

    def test_07_prefix_invariance_passes_causal_feature(self) -> None:
        def causal_ma(df: pd.DataFrame) -> pd.Series:
            return df["close"].rolling(20, min_periods=20).mean()

        cutoffs = [self.subbars.index[600], self.subbars.index[1500], self.subbars.index[2400]]
        res = assert_prefix_invariant(causal_ma, self.subbars, cutoffs, mode="both", atol=1e-12)
        self.assertTrue(res["passed"])
        self.assertLessEqual(res["max_abs_diff"], 1e-12)

    def test_08_prefix_invariance_catches_centered_lookahead_feature(self) -> None:
        def leaky_centered(df: pd.DataFrame) -> pd.Series:
            return df["close"].rolling(21, center=True, min_periods=1).mean()

        cutoffs = [self.subbars.index[1200]]
        with self.assertRaises(LeakageError):
            assert_prefix_invariant(leaky_centered, self.subbars, cutoffs, mode="both", atol=1e-12)

    def test_09_prefix_invariance_catches_global_zscore_normalization_leak(self) -> None:
        def leaky_zscore(df: pd.DataFrame) -> pd.Series:
            c = df["close"]
            return (c - c.mean()) / c.std()

        cutoffs = [self.subbars.index[1200]]
        with self.assertRaises(LeakageError):
            assert_prefix_invariant(leaky_zscore, self.subbars, cutoffs, mode="truncate", atol=1e-12)

    def test_10_future_subbar_mutation_catches_buggy_outside_bar_oco(self) -> None:
        with self.assertRaises(LeakageError):
            assert_future_subbar_mutation_invariant(
                lambda df: simulate_buggy_outside_bar_oco(df, tp_r=1.5, cost_r=0.02),
                self.subbars,
                tol=1e-12,
                max_trades_to_check=20,
            )

    def test_11_future_subbar_mutation_passes_causal_first_touch_oco(self) -> None:
        res = assert_future_subbar_mutation_invariant(
            lambda df: simulate_causal_first_touch_oco(df, tp_r=1.5, cost_r=0.02),
            self.subbars,
            tol=1e-12,
            max_trades_to_check=20,
        )
        self.assertTrue(res["passed"])
        self.assertLessEqual(res["max_entry_diff"], 1e-12)
        self.assertLessEqual(res["max_exit_diff"], 1e-12)

    def test_12_outside_bar_bug_inflates_expectancy_vs_causal_oco(self) -> None:
        buggy = simulate_buggy_outside_bar_oco(self.subbars, tp_r=1.5, cost_r=0.02)
        causal = simulate_causal_first_touch_oco(self.subbars, tp_r=1.5, cost_r=0.02)
        self.assertGreater(len(causal), len(buggy))
        self.assertGreater(float(buggy["net_r"].mean()), float(causal["net_r"].mean()) + 0.05)


class TestFalsificationAndMetricHygiene(unittest.TestCase):
    def test_13_wicked_rademacher_ohlc_invariants_and_zero_drift(self) -> None:
        bundle = generate_wicked_rademacher_ohlc(
            n_paths=200, n_coarse_bars=60, subbars_per_bar=10, base_price=2000.0, antithetic=True, seed=77
        )
        o, h, l, c = bundle["open"], bundle["high"], bundle["low"], bundle["close"]
        self.assertTrue(np.all(h >= np.maximum(o, c) - 1e-12))
        self.assertTrue(np.all(l <= np.minimum(o, c) + 1e-12))
        wick_bars = (h > np.maximum(o, c)) | (l < np.minimum(o, c))
        self.assertGreater(float(np.mean(wick_bars)), 0.75)
        mean_final = float(np.mean(c[:, -1]))
        self.assertAlmostEqual(mean_final, 2000.0, delta=10.0)

    def test_14_wicked_bar_grid_falsification_exposes_coarse_illusion_vs_causal(self) -> None:
        res = run_wicked_bar_grid_falsification(
            n_paths=300, n_coarse_bars=150, subbars_per_bar=12, seed=20261127
        )
        self.assertTrue(res["coarse_bar_illusion_detected"])
        self.assertTrue(res["martingale_conservation_passed"])
        self.assertGreater(res["naive_coarse_bar"]["t_stat_vs_1"], 5.0)
        self.assertLess(abs(res["causal_subbar"]["t_stat_vs_1"]), 3.0)

    def test_15_deflated_sharpe_ratio_monotonically_penalizes_trial_count(self) -> None:
        dsr_1, sr_star_1 = deflated_sharpe_ratio(1.2, n_obs=1000, skew=0.0, kurtosis_total=3.0, n_trials=1)
        dsr_50, sr_star_50 = deflated_sharpe_ratio(1.2, n_obs=1000, skew=0.0, kurtosis_total=3.0, n_trials=50)
        dsr_1000, sr_star_1000 = deflated_sharpe_ratio(1.2, n_obs=1000, skew=0.0, kurtosis_total=3.0, n_trials=1000)
        self.assertEqual(sr_star_1, 0.0)
        self.assertGreater(sr_star_50, sr_star_1)
        self.assertGreater(sr_star_1000, sr_star_50)
        self.assertGreater(dsr_1, dsr_50)
        self.assertGreater(dsr_50, dsr_1000)

    def test_16_holm_and_bonferroni_multiple_testing_adjustments(self) -> None:
        pvals = {"a": 0.005, "b": 0.020, "c": 0.030, "d": 0.500}
        holm = holm_bonferroni_adjust(pvals, alpha=0.05)
        self.assertTrue(holm["a"]["reject_null"])
        self.assertFalse(holm["b"]["reject_null"])
        self.assertFalse(holm["c"]["reject_null"])
        self.assertAlmostEqual(holm["a"]["adj_p"], 0.020, places=9)
        self.assertAlmostEqual(holm["b"]["adj_p"], 0.060, places=9)

        bonf = bonferroni_adjust(pvals, alpha=0.05, n_total_trials=100)
        self.assertAlmostEqual(bonf["a"]["adj_p"], 0.500, places=9)
        self.assertFalse(bonf["a"]["reject_null"])

    def test_17_hygienic_metrics_separates_sharpe_ex_rf_and_prevents_double_count(self) -> None:
        rng = np.random.default_rng(123)
        idx = pd.bdate_range("2023-01-02", periods=500, tz="UTC")
        ret = pd.Series(rng.normal(0.0005, 0.008, size=500), index=idx)
        rf = 0.05 / 252.0

        m = compute_hygienic_metrics(ret, rf_daily=rf, is_excess_input=False)
        self.assertNotIn("sharpe", m)
        self.assertLess(m["sharpe_ex_rf"], m["ret_over_vol_rf0"])

        dc = assert_no_rf_double_count(ret, rf_daily=rf, tol=1e-12)
        self.assertLessEqual(dc["diff_sharpe_ex_rf"], 1e-12)
        self.assertLessEqual(dc["diff_ret_over_vol_rf0"], 1e-12)


class TestDimensionlessContractNormalization(unittest.TestCase):
    def setUp(self) -> None:
        self.comex_gc = ContractSpec(
            symbol="GC",
            settlement_currency="USD",
            contract_size=100.0,
            tick_size=0.10,
            tick_value_loss=10.00,
            commission_per_contract=3.00,
        )
        self.comex_mgc = ContractSpec(
            symbol="MGC",
            settlement_currency="USD",
            contract_size=10.0,
            tick_size=0.10,
            tick_value_loss=1.00,
            commission_per_contract=0.30,
        )
        self.comex_mgc_unscaled = ContractSpec(
            symbol="MGC_BAD_FEE",
            settlement_currency="USD",
            contract_size=10.0,
            tick_size=0.10,
            tick_value_loss=1.00,
            commission_per_contract=3.00,
        )
        self.lse_gbp = ContractSpec(
            symbol="UK_EQ_GBP",
            settlement_currency="GBP",
            contract_size=100.0,
            tick_size=0.01,
            tick_value_loss=1.00,
            commission_per_contract=3.00,
        )
        self.lse_gbx_bad = ContractSpec(
            symbol="UK_EQ_GBX_BAD",
            settlement_currency="GBP",
            contract_size=100.0,
            tick_size=0.01,
            tick_value_loss=0.01,
            commission_per_contract=3.00,
        )

    def test_18_value_per_price_and_risk_sizing_micro_futures(self) -> None:
        self.assertAlmostEqual(value_per_price_unit(self.comex_gc), 100.0, places=9)
        self.assertAlmostEqual(value_per_price_unit(self.comex_mgc), 10.0, places=9)
        # $50,000 equity at 0.5% risk = $250 budget; stop=$10/oz on MGC (V_px=10) -> 2.5 -> 2 contracts
        res = size_position_by_risk(
            self.comex_mgc,
            equity_currency=50_000.0,
            risk_frac=0.005,
            stop_distance_price=10.0,
            spread_price=0.20,
            slippage_oneway_price=0.05,
        )
        self.assertAlmostEqual(res.contracts, 2.0, places=6)
        self.assertAlmostEqual(res.commission_price_equiv, 0.03, places=6)
        self.assertTrue(res.passes_cost_gate)

    def test_19_multiplier_unit_invariance_holds_for_gc_mgc_and_rejects_unscaled_fee(self) -> None:
        inv = assert_multiplier_unit_invariance(self.comex_gc, self.comex_mgc)
        self.assertTrue(inv["invariant"])
        self.assertAlmostEqual(inv["multiplier_ratio"], 10.0, places=9)
        self.assertAlmostEqual(inv["standard_contracts"], 1.0, places=9)
        self.assertAlmostEqual(inv["micro_contracts"], 10.0, places=9)
        self.assertLessEqual(inv["max_diff"], 1e-9)

        with self.assertRaises(DimensionalMismatchError):
            assert_multiplier_unit_invariance(self.comex_gc, self.comex_mgc_unscaled)

    def test_20_diagnose_10x_multiplier_and_100x_subunit_fee_distortion(self) -> None:
        diag_10x = diagnose_multiplier_mismatch(
            self.comex_mgc,
            self.comex_mgc_unscaled,
            equity_currency=50_000.0,
            risk_frac=0.005,
            stop_distance_price=2.50,
            spread_price=0.20,
            slippage_oneway_price=0.05,
            max_cost_to_risk=0.20,
        )
        self.assertAlmostEqual(diag_10x["commission_inflation_factor"], 10.0, places=6)
        self.assertTrue(diag_10x["correct_passes_gate"])
        self.assertFalse(diag_10x["mismatched_passes_gate"])

        diag_100x = diagnose_multiplier_mismatch(
            self.lse_gbp,
            self.lse_gbx_bad,
            equity_currency=250_000.0,
            risk_frac=0.005,
            stop_distance_price=10.0,
            spread_price=0.20,
            slippage_oneway_price=0.05,
            max_cost_to_risk=0.20,
        )
        self.assertAlmostEqual(diag_100x["commission_inflation_factor"], 100.0, places=6)
        self.assertTrue(diag_100x["correct_passes_gate"])
        self.assertFalse(diag_100x["mismatched_passes_gate"])
        self.assertGreater(diag_100x["min_stop_for_gate_mismatched"], 15.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
