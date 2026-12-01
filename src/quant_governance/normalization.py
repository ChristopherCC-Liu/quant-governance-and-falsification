"""Dimensionless Exchange Contract-Multiplier & Settlement-Currency Normalization.

Prevents silent 10x / 100x position-sizing, fee, and cost-gate distortions when porting
research models across exchange contract sizes (e.g., COMEX Standard Gold Futures `GC`
100 oz vs. Micro Gold Futures `MGC` 10 oz) or mismatched quote/settlement currency units
(e.g., GBP pounds vs. GBX pence).

Core operator:
    V_px = tick_value_loss / tick_size   (settlement currency per 1.0 price unit per contract)

With `V_px`:
    - 1-contract stop-loss risk in settlement currency = stop_distance_price * V_px
    - Risk-normalized contract count                   = (equity * risk_frac) / (stop_distance_price * V_px)
    - Round-trip fee expressed in price units          = commission_per_contract / V_px
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


class DimensionalMismatchError(ValueError):
    """Raised when contract specifications or multiplier unit-invariance invariants fail."""


@dataclass(frozen=True)
class ContractSpec:
    """Exchange-agnostic futures or equity contract specification for risk normalization."""

    symbol: str
    settlement_currency: str
    contract_size: float
    tick_size: float
    tick_value_loss: float
    commission_per_contract: float
    min_contracts: float = 1.0
    contract_step: float = 1.0
    max_contracts: float = 1000.0

    def __post_init__(self) -> None:
        for field_name in (
            "contract_size",
            "tick_size",
            "tick_value_loss",
            "min_contracts",
            "contract_step",
            "max_contracts",
        ):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{field_name} must be positive and finite, got {val!r}.")
        if not math.isfinite(self.commission_per_contract) or self.commission_per_contract < 0.0:
            raise ValueError("commission_per_contract must be finite and >= 0.")
        if self.max_contracts < self.min_contracts:
            raise ValueError("max_contracts must be >= min_contracts.")


@dataclass(frozen=True)
class PositionSizingResult:
    """Result of dimensionless risk sizing and transaction cost-gate evaluation."""

    contracts: float
    raw_contracts: float
    value_per_price: float
    risk_budget_currency: float
    actual_risk_currency: float
    commission_price_equiv: float
    total_trip_cost_price: float
    cost_to_risk_ratio: float
    passes_cost_gate: bool


def value_per_price_unit(spec: ContractSpec) -> float:
    """Compute settlement-currency value per 1.0 price unit per contract: `tick_value_loss / tick_size`."""
    v_px = float(spec.tick_value_loss) / float(spec.tick_size)
    if not math.isfinite(v_px) or v_px <= 0.0:
        raise DimensionalMismatchError(f"Invalid value_per_price_unit={v_px!r} for {spec.symbol}.")
    return v_px


def _floor_to_step(raw_qty: float, step: float) -> float:
    steps = math.floor((raw_qty + 1e-12) / step)
    return round(steps * step, 10)


def size_position_by_risk(
    spec: ContractSpec,
    *,
    equity_currency: float,
    risk_frac: float,
    stop_distance_price: float,
    spread_price: float = 0.0,
    slippage_oneway_price: float = 0.0,
    max_cost_to_risk: float = 0.20,
) -> PositionSizingResult:
    """Size a position strictly in dimensionless risk units using `V_px = tick_value_loss / tick_size`."""
    if not math.isfinite(equity_currency) or equity_currency <= 0.0:
        raise ValueError("equity_currency must be positive and finite.")
    if not math.isfinite(risk_frac) or not (0.0 < risk_frac <= 1.0):
        raise ValueError("risk_frac must lie in (0, 1].")
    if not math.isfinite(stop_distance_price) or stop_distance_price <= 0.0:
        raise ValueError("stop_distance_price must be positive and finite.")
    if spread_price < 0.0 or slippage_oneway_price < 0.0:
        raise ValueError("spread_price and slippage_oneway_price must be >= 0.")

    v_px = value_per_price_unit(spec)
    risk_budget = float(equity_currency) * float(risk_frac)
    raw_contracts = risk_budget / (float(stop_distance_price) * v_px)

    snapped = _floor_to_step(raw_contracts, spec.contract_step)
    if snapped < spec.min_contracts:
        contracts = 0.0
    else:
        contracts = min(snapped, spec.max_contracts)

    actual_risk = contracts * float(stop_distance_price) * v_px
    comm_price_equiv = float(spec.commission_per_contract) / v_px
    trip_cost_price = float(spread_price) + 2.0 * float(slippage_oneway_price) + comm_price_equiv
    cost_to_risk = trip_cost_price / float(stop_distance_price)
    passes_gate = bool(contracts >= spec.min_contracts and cost_to_risk <= float(max_cost_to_risk))

    return PositionSizingResult(
        contracts=float(contracts),
        raw_contracts=float(raw_contracts),
        value_per_price=float(v_px),
        risk_budget_currency=float(risk_budget),
        actual_risk_currency=float(actual_risk),
        commission_price_equiv=float(comm_price_equiv),
        total_trip_cost_price=float(trip_cost_price),
        cost_to_risk_ratio=float(cost_to_risk),
        passes_cost_gate=passes_gate,
    )


def diagnose_multiplier_mismatch(
    correct_spec: ContractSpec,
    mismatched_spec: ContractSpec,
    *,
    equity_currency: float = 50_000.0,
    risk_frac: float = 0.005,
    stop_distance_price: float = 2.50,
    spread_price: float = 0.20,
    slippage_oneway_price: float = 0.05,
    max_cost_to_risk: float = 0.20,
) -> dict[str, Any]:
    """Quantify fee & cost-gate distortion when contract multiplier or settlement unit is misconfigured."""
    correct_res = size_position_by_risk(
        correct_spec,
        equity_currency=equity_currency,
        risk_frac=risk_frac,
        stop_distance_price=stop_distance_price,
        spread_price=spread_price,
        slippage_oneway_price=slippage_oneway_price,
        max_cost_to_risk=max_cost_to_risk,
    )
    mismatched_res = size_position_by_risk(
        mismatched_spec,
        equity_currency=equity_currency,
        risk_frac=risk_frac,
        stop_distance_price=stop_distance_price,
        spread_price=spread_price,
        slippage_oneway_price=slippage_oneway_price,
        max_cost_to_risk=max_cost_to_risk,
    )

    comm_inflation = (
        mismatched_res.commission_price_equiv / correct_res.commission_price_equiv
        if correct_res.commission_price_equiv > 0
        else float("inf")
    )
    min_stop_correct = correct_res.total_trip_cost_price / max_cost_to_risk
    min_stop_mismatched = mismatched_res.total_trip_cost_price / max_cost_to_risk

    return {
        "correct_v_px": correct_res.value_per_price,
        "mismatched_v_px": mismatched_res.value_per_price,
        "correct_contracts": correct_res.contracts,
        "mismatched_contracts": mismatched_res.contracts,
        "correct_comm_price_equiv": correct_res.commission_price_equiv,
        "mismatched_comm_price_equiv": mismatched_res.commission_price_equiv,
        "commission_inflation_factor": float(comm_inflation),
        "correct_cost_to_risk": correct_res.cost_to_risk_ratio,
        "mismatched_cost_to_risk": mismatched_res.cost_to_risk_ratio,
        "correct_passes_gate": correct_res.passes_cost_gate,
        "mismatched_passes_gate": mismatched_res.passes_cost_gate,
        "min_stop_for_gate_correct": float(min_stop_correct),
        "min_stop_for_gate_mismatched": float(min_stop_mismatched),
    }


def assert_multiplier_unit_invariance(
    standard_spec: ContractSpec,
    micro_spec: ContractSpec,
    *,
    equity_currency: float = 200_000.0,
    risk_frac: float = 0.005,
    stop_distance_price: float = 10.0,
    spread_price: float = 0.20,
    slippage_oneway_price: float = 0.05,
    max_cost_to_risk: float = 0.20,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Assert exact multiplier-scaling invariance across standard vs. micro contracts (e.g. GC 100 oz vs MGC 10 oz).

    For a properly scaled micro contract with `contract_size_std / contract_size_micro == K`:
    - `V_px_std / V_px_micro == K`
    - At identical equity & stop distance, `raw_contracts_micro == K * raw_contracts_std`
    - Total underlying notional exposure (`raw_contracts * contract_size`) is identical
    - Per-unit price-equivalent fee (`commission_per_contract / V_px`) and `cost_to_risk_ratio` are identical.
    """
    v_std = value_per_price_unit(standard_spec)
    v_mic = value_per_price_unit(micro_spec)
    size_ratio = float(standard_spec.contract_size) / float(micro_spec.contract_size)
    vpx_ratio = v_std / v_mic

    res_std = size_position_by_risk(
        standard_spec,
        equity_currency=equity_currency,
        risk_frac=risk_frac,
        stop_distance_price=stop_distance_price,
        spread_price=spread_price,
        slippage_oneway_price=slippage_oneway_price,
        max_cost_to_risk=max_cost_to_risk,
    )
    res_mic = size_position_by_risk(
        micro_spec,
        equity_currency=equity_currency,
        risk_frac=risk_frac,
        stop_distance_price=stop_distance_price,
        spread_price=spread_price,
        slippage_oneway_price=slippage_oneway_price,
        max_cost_to_risk=max_cost_to_risk,
    )

    diff_ratio = abs(vpx_ratio - size_ratio)
    diff_comm = abs(res_std.commission_price_equiv - res_mic.commission_price_equiv)
    diff_c2r = abs(res_std.cost_to_risk_ratio - res_mic.cost_to_risk_ratio)
    notional_std = res_std.raw_contracts * float(standard_spec.contract_size)
    notional_mic = res_mic.raw_contracts * float(micro_spec.contract_size)
    diff_notional = abs(notional_std - notional_mic)

    max_err = max(diff_ratio, diff_comm, diff_c2r, diff_notional)
    if max_err > tol:
        raise DimensionalMismatchError(
            f"Contract-multiplier unit-invariance violated: diff_ratio={diff_ratio:.3e}, "
            f"diff_comm={diff_comm:.3e}, diff_c2r={diff_c2r:.3e}, diff_notional={diff_notional:.3e}."
        )

    return {
        "invariant": True,
        "multiplier_ratio": float(size_ratio),
        "standard_v_px": float(v_std),
        "micro_v_px": float(v_mic),
        "standard_contracts": float(res_std.contracts),
        "micro_contracts": float(res_mic.contracts),
        "underlying_units_exposure": float(notional_std),
        "commission_price_equiv": float(res_std.commission_price_equiv),
        "cost_to_risk_ratio": float(res_std.cost_to_risk_ratio),
        "max_diff": float(max_err),
    }
