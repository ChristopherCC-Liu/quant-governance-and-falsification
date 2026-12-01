"""Cryptographic Pre-Registration Lockbox, Single-Use Holdout Guard & Hash-Chained Trial Ledger.

Portable single-process reference implementation of three epistemic-governance
primitives that prevent silent p-hacking, unlogged trial restarts, and accidental
holdout snooping:

1. `write_prereg_manifest` / `verify_prereg_manifest`:
   Writes a canonical sorted JSON manifest alongside a `.sha256.json` companion seal
   binding the canonical JSON SHA-256, raw file-byte SHA-256, and an HMAC signing key.
2. `HoldoutLockGuard`:
   Blocks any date range or `DatetimeIndex` DataFrame/Series touching `>= holdout_start`
   unless a cryptographic single-use HMAC-SHA256 `HoldoutUnlockToken` is presented.
   Each token can be issued once (`ISSUE`) and consumed at most once (`CONSUME`);
   replaying a consumed token, forging a signature, or tampering with the sealed
   manifest appends a `DENY` audit record and raises `HoldoutLockError`.
3. `TrialLedger`:
   Append-only JSONL ledger with `prev_row_sha256 -> row_sha256` hash chaining
   (`"GENESIS"` at `n = 1`), monotonic trial counter `n`, and parameter-drift rejection.

# [MOAT REDACTED / 生产级并发锁与实盘风控状态机已抽离]
# Distributed cross-process lock coordination, crash-recovery journals, hardware-backed
# key custody, and live execution risk state machines are withheld as proprietary IP.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
from typing import Any

import numpy as np
import pandas as pd


class HoldoutLockError(PermissionError):
    """Raised when sealed holdout data is accessed without a valid single-use unlock token."""


@dataclass(frozen=True)
class HoldoutUnlockToken:
    """Cryptographic single-use HMAC-SHA256 holdout unlock token bound to a manifest seal."""

    token_id: str
    manifest_sha256: str
    nonce: str
    reason: str
    approver: str
    issued_utc: str
    signature_sha256: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HoldoutUnlockToken:
        return cls(
            token_id=str(data["token_id"]),
            manifest_sha256=str(data["manifest_sha256"]),
            nonce=str(data["nonce"]),
            reason=str(data["reason"]),
            approver=str(data["approver"]),
            issued_utc=str(data["issued_utc"]),
            signature_sha256=str(data["signature_sha256"]),
        )


def _to_jsonable(obj: Any, *, allow_nonfinite: bool = False) -> Any:
    """Recursively convert numpy/pandas/Path scalars to strict JSON-native types."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            if allow_nonfinite:
                return None
            raise ValueError(f"Non-finite float {obj!r} is not allowed in canonical JSON.")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            if allow_nonfinite:
                return None
            raise ValueError(f"Non-finite numpy float {val!r} is not allowed in canonical JSON.")
        return val
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v, allow_nonfinite=allow_nonfinite) for v in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v, allow_nonfinite=allow_nonfinite) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v, allow_nonfinite=allow_nonfinite) for k, v in obj.items()}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _canonical_json_bytes(obj: Any) -> bytes:
    normalized = _to_jsonable(obj, allow_nonfinite=False)
    return json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest over sorted, compact, strict JSON."""
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as fh:
            tmp = Path(fh.name)
            fh.write(text)
            fh.flush()
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def _to_utc_timestamp(raw_ts: str | pd.Timestamp | datetime) -> pd.Timestamp:
    """Normalize a naive or tz-aware timestamp into a UTC `pd.Timestamp`."""
    ts = pd.Timestamp(raw_ts)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _align_ts_to_tz(raw_ts: str | pd.Timestamp | datetime, target_tz: Any) -> pd.Timestamp:
    """Convert timestamp/date string to match `target_tz` (None or tzinfo)."""
    ts = pd.Timestamp(raw_ts)
    if target_tz is None:
        if ts.tzinfo is not None:
            return ts.tz_convert("UTC").tz_localize(None)
        return ts
    if ts.tzinfo is None:
        return ts.tz_localize(target_tz)
    return ts.tz_convert(target_tz)


def _resolve_seal_path(manifest_path: Path, seal_path: str | Path | None) -> Path:
    if seal_path is not None:
        return Path(seal_path)
    return manifest_path.with_suffix(".sha256.json")


def _compute_token_hmac(
    seal_salt_hex: str,
    *,
    token_id: str,
    manifest_sha256: str,
    nonce: str,
    reason: str,
    approver: str,
    issued_utc: str,
) -> str:
    msg = _canonical_json_bytes(
        {
            "approver": approver,
            "issued_utc": issued_utc,
            "manifest_sha256": manifest_sha256,
            "nonce": nonce,
            "reason": reason,
            "token_id": token_id,
        }
    )
    key = bytes.fromhex(seal_salt_hex)
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def write_prereg_manifest(
    manifest_dict: dict[str, Any],
    manifest_path: str | Path,
    seal_path: str | Path | None = None,
    *,
    holdout_start: str = "2025-10-01",
    holdout_end: str = "2026-09-30",
) -> dict[str, Any]:
    """Write a canonical pre-registration manifest JSON and companion `.sha256.json` seal."""
    if not isinstance(manifest_dict, dict):
        raise TypeError("manifest_dict must be a dict.")

    m_path = Path(manifest_path)
    s_path = _resolve_seal_path(m_path, seal_path)

    clean_manifest = _to_jsonable(manifest_dict, allow_nonfinite=False)
    manifest_sha = canonical_sha256(clean_manifest)
    manifest_text = (
        json.dumps(clean_manifest, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n"
    )
    _atomic_write_text(m_path, manifest_text)
    file_bytes_sha = hashlib.sha256(m_path.read_bytes()).hexdigest()

    seal_salt = secrets.token_hex(32)
    hmac_key_sha = hashlib.sha256(bytes.fromhex(seal_salt)).hexdigest()

    seal: dict[str, Any] = {
        "schema_version": "prereg_seal_v1",
        "manifest_filename": m_path.name,
        "manifest_sha256": manifest_sha,
        "file_bytes_sha256": file_bytes_sha,
        "seal_salt": seal_salt,
        "hmac_key_sha256": hmac_key_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_start": str(holdout_start),
        "holdout_end": str(holdout_end),
        "single_use_tokens_issued": [],
        "consumed_tokens": [],
        "unlocked_utc": None,
        "unlock_reason": None,
    }
    seal_text = (
        json.dumps(seal, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    _atomic_write_text(s_path, seal_text)
    return seal


def verify_prereg_manifest(
    manifest_path: str | Path,
    seal_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 integrity of a pre-registration manifest against its companion seal.

    Raises `ValueError` on any canonical JSON, file-byte, or seal-key digest mismatch.
    """
    m_path = Path(manifest_path)
    s_path = _resolve_seal_path(m_path, seal_path)

    if not m_path.exists():
        raise FileNotFoundError(f"Pre-registration manifest not found: {m_path}")
    if not s_path.exists():
        raise FileNotFoundError(f"Pre-registration seal not found: {s_path}")

    manifest_bytes = m_path.read_bytes()
    try:
        manifest_obj = json.loads(manifest_bytes.decode("utf-8"))
        seal = json.loads(s_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse manifest or seal JSON: {exc}") from exc

    observed_canonical_sha = canonical_sha256(manifest_obj)
    expected_canonical_sha = seal.get("manifest_sha256")
    if observed_canonical_sha != expected_canonical_sha:
        raise ValueError(
            "Pre-registration manifest SHA-256 mismatch: "
            f"expected={expected_canonical_sha}, observed={observed_canonical_sha}."
        )

    expected_bytes_sha = seal.get("file_bytes_sha256")
    observed_bytes_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_bytes_sha is not None and observed_bytes_sha != expected_bytes_sha:
        raise ValueError(
            "Pre-registration manifest file-byte SHA-256 mismatch: "
            f"expected={expected_bytes_sha}, observed={observed_bytes_sha}."
        )

    seal_salt = seal.get("seal_salt")
    expected_key_sha = seal.get("hmac_key_sha256")
    if not isinstance(seal_salt, str) or len(seal_salt) < 32:
        raise ValueError("Pre-registration seal missing valid cryptographic seal_salt.")
    try:
        observed_key_sha = hashlib.sha256(bytes.fromhex(seal_salt)).hexdigest()
    except ValueError as exc:
        raise ValueError("Pre-registration seal_salt is not valid hex.") from exc
    if expected_key_sha is not None and not hmac.compare_digest(
        observed_key_sha, str(expected_key_sha)
    ):
        raise ValueError("Pre-registration seal hmac_key_sha256 mismatch.")

    return {
        "verified": True,
        "manifest_sha256": observed_canonical_sha,
        "file_bytes_sha256": observed_bytes_sha,
        "holdout_start": seal.get("holdout_start"),
        "holdout_end": seal.get("holdout_end"),
        "unlocked_utc": seal.get("unlocked_utc"),
        "n_tokens_issued": len(seal.get("single_use_tokens_issued", [])),
        "n_tokens_consumed": len(seal.get("consumed_tokens", [])),
        "seal": seal,
    }


def strict_slice_non_holdout(
    df_or_dict: pd.DataFrame | pd.Series | dict[str, Any],
    *,
    holdout_start: str,
) -> Any:
    """Return a deep copy sliced strictly `< holdout_start` (zero holdout exposure)."""
    if isinstance(df_or_dict, (pd.DataFrame, pd.Series)):
        if not isinstance(df_or_dict.index, pd.DatetimeIndex):
            raise TypeError(
                f"Expected DatetimeIndex for holdout slicing, got {type(df_or_dict.index).__name__}."
            )
        cut = _align_ts_to_tz(holdout_start, df_or_dict.index.tz)
        return df_or_dict.loc[df_or_dict.index < cut].copy(deep=True)
    if isinstance(df_or_dict, dict):
        return {
            k: strict_slice_non_holdout(v, holdout_start=holdout_start)
            for k, v in df_or_dict.items()
        }
    raise TypeError(
        f"Expected DataFrame, Series, or dict thereof; got {type(df_or_dict).__name__}."
    )


def _extract_max_timestamp_utc(obj: Any) -> pd.Timestamp | None:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        if not isinstance(obj.index, pd.DatetimeIndex):
            raise TypeError(
                f"Expected DatetimeIndex for holdout guard, got {type(obj.index).__name__}."
            )
        if len(obj) == 0:
            return None
        return _to_utc_timestamp(obj.index.max())
    if isinstance(obj, dict):
        max_ts: pd.Timestamp | None = None
        for v in obj.values():
            cand = _extract_max_timestamp_utc(v)
            if cand is not None and (max_ts is None or cand > max_ts):
                max_ts = cand
        return max_ts
    raise TypeError(f"Expected DataFrame, Series, or dict thereof; got {type(obj).__name__}.")


class HoldoutLockGuard:
    """Portable single-process runtime guard enforcing single-use sealed access to `[holdout_start, ...]`.

    # [MOAT REDACTED / 生产级并发锁与实盘风控状态机已抽离]
    # Multi-worker distributed lock leases, OS-level recovery journals, and live
    # execution risk gates are intentionally omitted from this public reference.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        seal_path: str | Path | None = None,
        audit_log_path: str | Path | None = None,
        holdout_start: str | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.seal_path = _resolve_seal_path(self.manifest_path, seal_path)
        self.audit_log_path = (
            Path(audit_log_path)
            if audit_log_path is not None
            else self.manifest_path.parent / "holdout_access_audit.jsonl"
        )
        resolved_holdout_start = holdout_start
        if resolved_holdout_start is None:
            resolved_holdout_start = "2025-10-01"
            if self.seal_path.exists():
                try:
                    seal_obj = json.loads(self.seal_path.read_text(encoding="utf-8"))
                    if isinstance(seal_obj, dict) and seal_obj.get("holdout_start"):
                        resolved_holdout_start = str(seal_obj["holdout_start"])
                except Exception:
                    pass
        self.holdout_start = str(resolved_holdout_start)
        self._holdout_start_utc = _to_utc_timestamp(self.holdout_start)

    def _append_audit(self, record: dict[str, Any]) -> None:
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        clean = _to_jsonable(record, allow_nonfinite=True)
        line = json.dumps(
            clean, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def read_audit_events(self) -> list[dict[str, Any]]:
        """Return all recorded ISSUE / CONSUME / DENY events from the audit log."""
        if not self.audit_log_path.exists():
            return []
        events: list[dict[str, Any]] = []
        for line in self.audit_log_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                events.append(json.loads(s))
        return events

    def issue_unlock_token(
        self,
        reason: str,
        approver: str = "research_lead",
    ) -> HoldoutUnlockToken:
        """Issue a single-use HMAC-SHA256 holdout unlock token bound to the sealed manifest."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string.")
        if not isinstance(approver, str) or not approver.strip():
            raise ValueError("approver must be a non-empty string.")

        try:
            verif = verify_prereg_manifest(self.manifest_path, self.seal_path)
        except (ValueError, FileNotFoundError) as exc:
            self._append_audit(
                {
                    "event": "ISSUE_DENIED",
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "approver": approver,
                    "reason": reason,
                    "error": str(exc),
                }
            )
            raise HoldoutLockError(
                f"Cannot issue unlock token: manifest seal verification failed: {exc}"
            ) from exc

        seal = dict(verif["seal"])
        token_id = f"htok_{secrets.token_hex(12)}"
        nonce = secrets.token_hex(32)
        issued_utc = datetime.now(timezone.utc).isoformat()
        manifest_sha = str(verif["manifest_sha256"])
        sig = _compute_token_hmac(
            str(seal["seal_salt"]),
            token_id=token_id,
            manifest_sha256=manifest_sha,
            nonce=nonce,
            reason=reason,
            approver=approver,
            issued_utc=issued_utc,
        )

        issued_list = list(seal.get("single_use_tokens_issued", []))
        issued_list.append(
            {
                "token_id": token_id,
                "manifest_sha256": manifest_sha,
                "approver": approver,
                "reason": reason,
                "issued_utc": issued_utc,
                "signature_sha256": sig,
            }
        )
        seal["single_use_tokens_issued"] = issued_list
        seal_text = (
            json.dumps(seal, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        _atomic_write_text(self.seal_path, seal_text)

        self._append_audit(
            {
                "event": "ISSUE",
                "utc": issued_utc,
                "token_id": token_id,
                "manifest_sha256": manifest_sha,
                "approver": approver,
                "reason": reason,
                "signature_sha256": sig,
            }
        )
        return HoldoutUnlockToken(
            token_id=token_id,
            manifest_sha256=manifest_sha,
            nonce=nonce,
            reason=reason,
            approver=approver,
            issued_utc=issued_utc,
            signature_sha256=sig,
        )

    def consume_unlock_token(
        self,
        token: HoldoutUnlockToken,
        consumer: str = "final_evaluation",
    ) -> dict[str, Any]:
        """Verify and permanently consume a single-use token; raises `HoldoutLockError` on reuse/tamper."""
        if not isinstance(token, HoldoutUnlockToken):
            raise HoldoutLockError(
                f"Expected HoldoutUnlockToken instance, got {type(token).__name__}."
            )

        now_utc = datetime.now(timezone.utc).isoformat()
        try:
            verif = verify_prereg_manifest(self.manifest_path, self.seal_path)
        except (ValueError, FileNotFoundError) as exc:
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": now_utc,
                    "consumer": consumer,
                    "token_id": token.token_id,
                    "error": f"manifest_integrity_failed: {exc}",
                }
            )
            raise HoldoutLockError(
                f"Holdout unlock denied: manifest seal verification failed: {exc}"
            ) from exc

        seal = dict(verif["seal"])
        manifest_sha = str(verif["manifest_sha256"])

        if not hmac.compare_digest(token.manifest_sha256, manifest_sha):
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": now_utc,
                    "consumer": consumer,
                    "token_id": token.token_id,
                    "error": "manifest_sha256_mismatch",
                }
            )
            raise HoldoutLockError(
                "Holdout unlock denied: token manifest_sha256 does not match sealed manifest."
            )

        expected_sig = _compute_token_hmac(
            str(seal["seal_salt"]),
            token_id=token.token_id,
            manifest_sha256=token.manifest_sha256,
            nonce=token.nonce,
            reason=token.reason,
            approver=token.approver,
            issued_utc=token.issued_utc,
        )
        if not hmac.compare_digest(expected_sig, token.signature_sha256):
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": now_utc,
                    "consumer": consumer,
                    "token_id": token.token_id,
                    "error": "invalid_hmac_signature",
                }
            )
            raise HoldoutLockError(
                "Holdout unlock denied: forged or corrupted token HMAC signature."
            )

        issued_records = list(seal.get("single_use_tokens_issued", []))
        matching_issued = [
            rec
            for rec in issued_records
            if rec.get("token_id") == token.token_id
            and hmac.compare_digest(str(rec.get("signature_sha256", "")), token.signature_sha256)
        ]
        if not matching_issued:
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": now_utc,
                    "consumer": consumer,
                    "token_id": token.token_id,
                    "error": "unregistered_token",
                }
            )
            raise HoldoutLockError(
                f"Holdout unlock denied: token {token.token_id!r} was not registered in seal."
            )

        consumed_records = list(seal.get("consumed_tokens", []))
        consumed_ids = {
            (c.get("token_id") if isinstance(c, dict) else str(c)) for c in consumed_records
        }
        if token.token_id in consumed_ids:
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": now_utc,
                    "consumer": consumer,
                    "token_id": token.token_id,
                    "error": "token_already_consumed",
                }
            )
            raise HoldoutLockError(
                f"Holdout unlock denied: single-use token {token.token_id!r} was already consumed."
            )

        consumed_records.append(
            {
                "token_id": token.token_id,
                "consumer": str(consumer),
                "consumed_utc": now_utc,
                "manifest_sha256": manifest_sha,
                "signature_sha256": token.signature_sha256,
            }
        )
        seal["consumed_tokens"] = consumed_records
        if seal.get("unlocked_utc") is None:
            seal["unlocked_utc"] = now_utc
            seal["unlock_reason"] = token.reason

        seal_text = (
            json.dumps(seal, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        _atomic_write_text(self.seal_path, seal_text)

        self._append_audit(
            {
                "event": "CONSUME",
                "utc": now_utc,
                "consumer": str(consumer),
                "token_id": token.token_id,
                "manifest_sha256": manifest_sha,
                "approver": token.approver,
                "reason": token.reason,
            }
        )
        return {
            "consumed": True,
            "token_id": token.token_id,
            "consumer": str(consumer),
            "consumed_utc": now_utc,
            "manifest_sha256": manifest_sha,
            "holdout_start": self.holdout_start,
        }

    def guard_date_range(
        self,
        start_date: str | pd.Timestamp | datetime,
        end_date: str | pd.Timestamp | datetime,
        *,
        unlock_token: HoldoutUnlockToken | None = None,
        consumer: str = "query",
    ) -> dict[str, Any]:
        """Block any date range touching `>= holdout_start` unless a valid token is consumed."""
        start_utc = _to_utc_timestamp(start_date)
        end_utc = _to_utc_timestamp(end_date)
        touches_holdout = (end_utc >= self._holdout_start_utc) or (
            start_utc >= self._holdout_start_utc
        )

        if not touches_holdout:
            return {
                "allowed": True,
                "touches_holdout": False,
                "token_consumed": False,
                "start_date": start_utc.isoformat(),
                "end_date": end_utc.isoformat(),
                "holdout_start": self.holdout_start,
            }

        if unlock_token is None:
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "consumer": str(consumer),
                    "start_date": start_utc.isoformat(),
                    "end_date": end_utc.isoformat(),
                    "error": "missing_unlock_token",
                }
            )
            raise HoldoutLockError(
                f"Date range [{start_utc.date()} .. {end_utc.date()}] touches sealed holdout "
                f"(>= {self.holdout_start}); valid single-use HoldoutUnlockToken required."
            )

        receipt = self.consume_unlock_token(unlock_token, consumer=consumer)
        return {
            "allowed": True,
            "touches_holdout": True,
            "token_consumed": True,
            "start_date": start_utc.isoformat(),
            "end_date": end_utc.isoformat(),
            "holdout_start": self.holdout_start,
            "receipt": receipt,
        }

    def guard_dataframe(
        self,
        df_or_dict: pd.DataFrame | pd.Series | dict[str, Any],
        *,
        unlock_token: HoldoutUnlockToken | None = None,
        consumer: str = "dataframe_read",
    ) -> dict[str, Any]:
        """Block any DataFrame/Series/dict whose index reaches `>= holdout_start` without token."""
        max_ts = _extract_max_timestamp_utc(df_or_dict)
        if max_ts is None or max_ts < self._holdout_start_utc:
            return {
                "allowed": True,
                "touches_holdout": False,
                "token_consumed": False,
                "max_timestamp": max_ts.isoformat() if max_ts is not None else None,
                "holdout_start": self.holdout_start,
            }

        if unlock_token is None:
            self._append_audit(
                {
                    "event": "DENY",
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "consumer": str(consumer),
                    "max_timestamp": max_ts.isoformat(),
                    "error": "missing_unlock_token",
                }
            )
            raise HoldoutLockError(
                f"DataFrame/Series max timestamp {max_ts.isoformat()} reaches sealed holdout "
                f"(>= {self.holdout_start}); valid single-use HoldoutUnlockToken required."
            )

        receipt = self.consume_unlock_token(unlock_token, consumer=consumer)
        return {
            "allowed": True,
            "touches_holdout": True,
            "token_consumed": True,
            "max_timestamp": max_ts.isoformat(),
            "holdout_start": self.holdout_start,
            "receipt": receipt,
        }

    def strict_slice_non_holdout(
        self,
        df_or_dict: pd.DataFrame | pd.Series | dict[str, Any],
    ) -> Any:
        """Safely slice input strictly `< self.holdout_start` with zero holdout exposure."""
        return strict_slice_non_holdout(df_or_dict, holdout_start=self.holdout_start)


class TrialLedger:
    """Portable, tamper-evident, SHA-256 hash-chained append-only JSONL trial ledger.

    Enforces:
    - Monotonic 1-indexed trial counter `n = 1, 2, ...` (never reset).
    - Unique `experiment_id` across rows: idempotent re-record if `(param_hash, family, split)`
      match; raises `ValueError` if parameters/family/split are mutated under an existing ID.
    - Cryptographic SHA-256 hash chain: each row stores `prev_row_sha256` (`"GENESIS"` at `n=1`,
      otherwise previous row's `row_sha256`) and `row_sha256` (canonical SHA-256 of the row
      excluding `row_sha256`). Any historical edit, deletion, or reordering fails verification.

    # [MOAT REDACTED / 生产级并发锁与实盘风控状态机已抽离]
    """

    GENESIS_HASH: str = "GENESIS"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def _compute_row_sha256(row_without_hash: Mapping[str, Any]) -> str:
        payload = {k: v for k, v in row_without_hash.items() if k != "row_sha256"}
        return canonical_sha256(payload)

    def _read_and_verify(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        expected_prev = self.GENESIS_HASH

        raw_text = self.path.read_text(encoding="utf-8")
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted JSONL at line {line_no}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object at line {line_no}.")

            expected_n = len(rows) + 1
            if rec.get("n") != expected_n:
                raise ValueError(
                    f"Non-monotonic trial counter at line {line_no}: "
                    f"expected n={expected_n}, got {rec.get('n')!r}; never reset N."
                )

            exp_id = rec.get("experiment_id")
            if not isinstance(exp_id, str) or not exp_id:
                raise ValueError(f"Missing or invalid experiment_id at line {line_no}.")
            if exp_id in seen_ids:
                raise ValueError(f"Duplicate experiment_id {exp_id!r} at line {line_no}.")
            seen_ids.add(exp_id)

            prev_hash = rec.get("prev_row_sha256")
            if prev_hash != expected_prev:
                raise ValueError(
                    f"Hash-chain broken at line {line_no} (n={expected_n}): "
                    f"expected prev_row_sha256={expected_prev!r}, got {prev_hash!r}."
                )

            stored_hash = rec.get("row_sha256")
            if not isinstance(stored_hash, str) or len(stored_hash) != 64:
                raise ValueError(
                    f"Missing or invalid row_sha256 at line {line_no} (n={expected_n})."
                )
            computed_hash = self._compute_row_sha256(rec)
            if not hmac.compare_digest(stored_hash, computed_hash):
                raise ValueError(
                    f"Tampered ledger row detected at line {line_no} (n={expected_n}): "
                    f"stored row_sha256={stored_hash} != computed={computed_hash}."
                )

            expected_prev = stored_hash
            rows.append(rec)
        return rows

    def read_all(self) -> list[dict[str, Any]]:
        """Read and cryptographically verify every row in the trial ledger."""
        return self._read_and_verify()

    def verify_chain(self) -> dict[str, Any]:
        """Verify the entire SHA-256 hash chain and return a verification summary."""
        rows = self.read_all()
        return {
            "verified": True,
            "n_rows": len(rows),
            "head_sha256": rows[-1]["row_sha256"] if rows else self.GENESIS_HASH,
        }

    def count(self) -> int:
        """Return total number of verified trials (`N`)."""
        return len(self.read_all())

    def record(
        self,
        experiment_id: str,
        family: str,
        split: str,
        params: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        hypothesis: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        """Append a hash-chained trial record to the JSONL ledger."""
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family must be a non-empty string.")
        if not isinstance(split, str) or not split.strip():
            raise ValueError("split must be a non-empty string.")
        if not isinstance(params, dict):
            raise TypeError("params must be a dict.")

        clean_params = _to_jsonable(params, allow_nonfinite=False)
        param_hash = canonical_sha256(clean_params)
        clean_metrics = _to_jsonable(metrics, allow_nonfinite=True) if metrics is not None else None

        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = self._read_and_verify()
        for old in rows:
            if old["experiment_id"] == experiment_id:
                if (
                    old.get("param_hash") != param_hash
                    or old.get("family") != family
                    or old.get("split") != split
                ):
                    raise ValueError(
                        f"existing experiment_id {experiment_id!r} cannot hide changed parameters"
                    )
                return old

        prev_hash = rows[-1]["row_sha256"] if rows else self.GENESIS_HASH
        row: dict[str, Any] = {
            "n": len(rows) + 1,
            "experiment_id": experiment_id,
            "family": family,
            "split": split,
            "param_hash": param_hash,
            "params": clean_params,
            "metrics": clean_metrics,
            "hypothesis": str(hypothesis),
            "notes": str(notes),
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "prev_row_sha256": prev_hash,
        }
        row["row_sha256"] = self._compute_row_sha256(row)

        line = json.dumps(
            row,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        return row
