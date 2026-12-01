"""Quantitative Research Governance, Strict Causality & Anti-Overfitting Toolkit.

Sanitized standalone showcase demonstrating:
- Cryptographic pre-registration manifests, single-use HMAC holdout lock guards,
  and tamper-evident hash-chained trial ledgers (`lockbox`).
- Bit-level Prefix-Truncation and Future-Subbar-Mutation Invariance causality gates
  plus an outside-bar lookahead vs. causal OCO first-touch contrast (`causality`).
- Antithetic Rademacher zero-drift wicked-bar null generators, Bailey & Lopez de Prado
  Deflated Sharpe Ratio (DSR), Bonferroni/Holm multiple-testing corrections, and strict
  `sharpe_ex_rf` vs. `ret_over_vol_rf0` metric hygiene (`falsification`).
- Dimensionless exchange contract-multiplier & settlement-currency risk sizing
  (`tick_value_loss / tick_size`) and multiplier unit-invariance checks (`normalization`).
"""

from __future__ import annotations

from quant_governance.causality import (
    LeakageError,
    assert_future_subbar_mutation_invariant,
    assert_prefix_invariant,
    generate_synthetic_subbar_bars,
    simulate_buggy_outside_bar_oco,
    simulate_causal_first_touch_oco,
)
from quant_governance.falsification import (
    AccountingInvariantError,
    assert_no_rf_double_count,
    bonferroni_adjust,
    compute_hygienic_metrics,
    deflated_sharpe_ratio,
    generate_wicked_rademacher_ohlc,
    holm_bonferroni_adjust,
    run_wicked_bar_grid_falsification,
)
from quant_governance.lockbox import (
    HoldoutLockError,
    HoldoutLockGuard,
    HoldoutUnlockToken,
    TrialLedger,
    canonical_sha256,
    strict_slice_non_holdout,
    verify_prereg_manifest,
    write_prereg_manifest,
)
from quant_governance.normalization import (
    ContractSpec,
    DimensionalMismatchError,
    PositionSizingResult,
    assert_multiplier_unit_invariance,
    diagnose_multiplier_mismatch,
    size_position_by_risk,
    value_per_price_unit,
)

__all__ = [
    # lockbox
    "HoldoutLockError",
    "HoldoutUnlockToken",
    "HoldoutLockGuard",
    "TrialLedger",
    "canonical_sha256",
    "write_prereg_manifest",
    "verify_prereg_manifest",
    "strict_slice_non_holdout",
    # causality
    "LeakageError",
    "assert_prefix_invariant",
    "assert_future_subbar_mutation_invariant",
    "generate_synthetic_subbar_bars",
    "simulate_buggy_outside_bar_oco",
    "simulate_causal_first_touch_oco",
    # falsification
    "AccountingInvariantError",
    "assert_no_rf_double_count",
    "generate_wicked_rademacher_ohlc",
    "run_wicked_bar_grid_falsification",
    "deflated_sharpe_ratio",
    "bonferroni_adjust",
    "holm_bonferroni_adjust",
    "compute_hygienic_metrics",
    # normalization
    "ContractSpec",
    "DimensionalMismatchError",
    "PositionSizingResult",
    "value_per_price_unit",
    "size_position_by_risk",
    "diagnose_multiplier_mismatch",
    "assert_multiplier_unit_invariance",
]
