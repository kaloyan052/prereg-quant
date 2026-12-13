"""Pre-registration SHA-256 locking and append-only hash-chained audit ledger."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def _normalize_for_json(value: Any) -> Any:
    """Recursively normalize objects for deterministic canonical JSON serialization."""
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize_for_json(asdict(value))
    if isinstance(value, dict):
        return {str(k): _normalize_for_json(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_json(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("Canonical JSON does not permit NaN or Inf floats.")
        # Normalize -0.0 to 0.0 for cross-platform determinism
        return 0.0 if value == 0.0 else float(value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(value).__name__}")


def canonical_json(obj: Any) -> str:
    """Serialize an object to deterministic UTF-8 canonical JSON (sorted keys, compact separators)."""
    normalized = _normalize_for_json(obj)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: str | bytes) -> str:
    """Compute lowercase SHA-256 hexadecimal digest."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class PreRegSpec:
    """Pre-registered hypothesis and experimental protocol specification."""

    family_id: str
    hypothesis: str
    universe: list[str]
    discovery_window: tuple[str, str]
    holdout_window: tuple[str, str]
    cells: list[dict[str, Any]]
    cost_model: dict[str, Any]
    primary_metric: str = "net_spa_z1"
    notes: str = ""


def lock_spec(spec: dict[str, Any] | PreRegSpec) -> str:
    """Return the deterministic SHA-256 lock hash of a pre-registered specification."""
    return sha256_hex(canonical_json(spec))


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable record in the pre-registration hash chain."""

    seq: int
    timestamp_utc: str
    event_type: str
    family_id: str
    spec_hash: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp_utc": self.timestamp_utc,
            "event_type": self.event_type,
            "family_id": self.family_id,
            "spec_hash": self.spec_hash,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerEntry:
        return cls(
            seq=int(data["seq"]),
            timestamp_utc=str(data["timestamp_utc"]),
            event_type=str(data["event_type"]),
            family_id=str(data["family_id"]),
            spec_hash=str(data["spec_hash"]),
            payload=dict(data["payload"]),
            prev_hash=str(data["prev_hash"]),
            entry_hash=str(data["entry_hash"]),
        )


@dataclass(frozen=True)
class LedgerVerification:
    """Result of verifying ledger hash-chain integrity and holdout lifecycle invariants."""

    ok: bool
    n_entries: int
    head_hash: str
    errors: tuple[str, ...]

    def __bool__(self) -> bool:
        return self.ok


class PreRegLedger:
    """Append-only SHA-256 hash-chained audit ledger for pre-registration and holdout governance."""

    VALID_EVENTS = frozenset(
        {"PREREG_LOCK", "HOLDOUT_SEAL", "HOLDOUT_UNLOCK", "DISCOVERY_RESULT", "HOLDOUT_RESULT"}
    )

    def __init__(self, entries: list[LedgerEntry] | None = None) -> None:
        self._entries: list[LedgerEntry] = list(entries) if entries else []

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def head_hash(self) -> str:
        return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    @staticmethod
    def _compute_entry_hash(
        *,
        seq: int,
        timestamp_utc: str,
        event_type: str,
        family_id: str,
        spec_hash: str,
        payload: dict[str, Any],
        prev_hash: str,
    ) -> str:
        body = {
            "seq": seq,
            "timestamp_utc": timestamp_utc,
            "event_type": event_type,
            "family_id": family_id,
            "spec_hash": spec_hash,
            "payload": payload,
            "prev_hash": prev_hash,
        }
        return sha256_hex(canonical_json(body))

    def _append(
        self,
        *,
        event_type: str,
        family_id: str,
        spec_hash: str,
        payload: dict[str, Any],
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        if event_type not in self.VALID_EVENTS:
            raise ValueError(f"Unsupported event_type: {event_type!r}")
        seq = len(self._entries)
        ts = timestamp_utc or _utc_now_iso()
        prev_hash = self.head_hash
        normalized_payload = _normalize_for_json(payload)
        entry_hash = self._compute_entry_hash(
            seq=seq,
            timestamp_utc=ts,
            event_type=event_type,
            family_id=family_id,
            spec_hash=spec_hash,
            payload=normalized_payload,
            prev_hash=prev_hash,
        )
        entry = LedgerEntry(
            seq=seq,
            timestamp_utc=ts,
            event_type=event_type,
            family_id=family_id,
            spec_hash=spec_hash,
            payload=normalized_payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(entry)
        return entry

    def get_spec_hash(self, family_id: str) -> str | None:
        for e in self._entries:
            if e.family_id == family_id and e.event_type == "PREREG_LOCK":
                return e.spec_hash
        return None

    def _holdout_state(self, family_id: str) -> str:
        """Return 'UNSEALED', 'SEALED', or 'UNLOCKED' for a family_id."""
        state = "UNSEALED"
        for e in self._entries:
            if e.family_id != family_id:
                continue
            if e.event_type == "HOLDOUT_SEAL":
                state = "SEALED"
            elif e.event_type == "HOLDOUT_UNLOCK":
                state = "UNLOCKED"
        return state

    def is_holdout_sealed(self, family_id: str) -> bool:
        return self._holdout_state(family_id) == "SEALED"

    def is_holdout_unlocked(self, family_id: str) -> bool:
        return self._holdout_state(family_id) == "UNLOCKED"

    def register_family(
        self,
        family_id: str,
        spec: dict[str, Any] | PreRegSpec,
        *,
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        """Lock a pre-registered family specification and append PREREG_LOCK."""
        if not family_id or not family_id.strip():
            raise ValueError("family_id must be non-empty.")
        if self.get_spec_hash(family_id) is not None:
            raise ValueError(f"Family {family_id!r} is already pre-registered.")
        norm_spec = _normalize_for_json(spec)
        spec_hash = lock_spec(norm_spec)
        return self._append(
            event_type="PREREG_LOCK",
            family_id=family_id,
            spec_hash=spec_hash,
            payload={"spec": norm_spec},
            timestamp_utc=timestamp_utc,
        )

    def seal_holdout(
        self,
        family_id: str,
        holdout_start: str,
        holdout_end: str,
        dataset_digest: str,
        *,
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        """Record cryptographic seal on a family's blind holdout window."""
        spec_hash = self.get_spec_hash(family_id)
        if spec_hash is None:
            raise ValueError(f"Cannot seal holdout: family {family_id!r} is not pre-registered.")
        if self._holdout_state(family_id) != "UNSEALED":
            raise ValueError(f"Holdout for {family_id!r} is already sealed or unlocked.")
        return self._append(
            event_type="HOLDOUT_SEAL",
            family_id=family_id,
            spec_hash=spec_hash,
            payload={
                "holdout_start": holdout_start,
                "holdout_end": holdout_end,
                "dataset_digest": dataset_digest,
            },
            timestamp_utc=timestamp_utc,
        )

    def unlock_holdout(
        self,
        family_id: str,
        reason: str,
        approved_by: str,
        *,
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        """Explicitly unlock a sealed holdout window with an audit justification."""
        spec_hash = self.get_spec_hash(family_id)
        if spec_hash is None:
            raise ValueError(f"Cannot unlock holdout: family {family_id!r} is not pre-registered.")
        state = self._holdout_state(family_id)
        if state == "UNSEALED":
            raise ValueError(f"Cannot unlock holdout: family {family_id!r} was never sealed.")
        if state == "UNLOCKED":
            raise ValueError(f"Holdout for {family_id!r} is already unlocked (single-use holdout).")
        if not reason.strip() or not approved_by.strip():
            raise ValueError("Holdout unlock requires non-empty reason and approved_by.")
        return self._append(
            event_type="HOLDOUT_UNLOCK",
            family_id=family_id,
            spec_hash=spec_hash,
            payload={"reason": reason, "approved_by": approved_by},
            timestamp_utc=timestamp_utc,
        )

    def record_evaluation(
        self,
        family_id: str,
        stage: str,
        metrics: dict[str, Any],
        *,
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        """Record DISCOVERY or HOLDOUT evaluation metrics, enforcing lifecycle state."""
        spec_hash = self.get_spec_hash(family_id)
        if spec_hash is None:
            raise ValueError(f"Family {family_id!r} must be pre-registered before recording results.")
        stage_upper = stage.upper()
        if stage_upper == "DISCOVERY":
            event_type = "DISCOVERY_RESULT"
        elif stage_upper == "HOLDOUT":
            if self._holdout_state(family_id) != "UNLOCKED":
                raise PermissionError(
                    f"Holdout result rejected for {family_id!r}: holdout must be sealed and explicitly unlocked first."
                )
            event_type = "HOLDOUT_RESULT"
        else:
            raise ValueError(f"Unsupported evaluation stage: {stage!r} (expected 'DISCOVERY' or 'HOLDOUT').")
        return self._append(
            event_type=event_type,
            family_id=family_id,
            spec_hash=spec_hash,
            payload={"metrics": _normalize_for_json(metrics)},
            timestamp_utc=timestamp_utc,
        )

    def verify(self) -> LedgerVerification:
        """Verify full hash-chain integrity, spec hashes, and holdout audit-trail invariants."""
        errors: list[str] = []
        expected_prev = GENESIS_HASH
        registered_specs: dict[str, str] = {}
        holdout_states: dict[str, str] = {}

        for idx, entry in enumerate(self._entries):
            if entry.seq != idx:
                errors.append(f"seq mismatch at index {idx}: got {entry.seq}")
            if entry.prev_hash != expected_prev:
                errors.append(f"prev_hash mismatch at seq {idx}: expected {expected_prev}, got {entry.prev_hash}")
            if entry.event_type not in self.VALID_EVENTS:
                errors.append(f"invalid event_type at seq {idx}: {entry.event_type!r}")

            try:
                recomputed = self._compute_entry_hash(
                    seq=entry.seq,
                    timestamp_utc=entry.timestamp_utc,
                    event_type=entry.event_type,
                    family_id=entry.family_id,
                    spec_hash=entry.spec_hash,
                    payload=entry.payload,
                    prev_hash=entry.prev_hash,
                )
            except (TypeError, ValueError) as exc:
                errors.append(f"canonicalization error at seq {idx}: {exc}")
                recomputed = ""

            if recomputed != entry.entry_hash:
                errors.append(f"entry_hash tamper detected at seq {idx}: expected {recomputed}, got {entry.entry_hash}")

            fid = entry.family_id
            if entry.event_type == "PREREG_LOCK":
                if fid in registered_specs:
                    errors.append(f"duplicate PREREG_LOCK for {fid!r} at seq {idx}")
                spec_obj = entry.payload.get("spec")
                if not isinstance(spec_obj, dict) or lock_spec(spec_obj) != entry.spec_hash:
                    errors.append(f"spec_hash mismatch in PREREG_LOCK for {fid!r} at seq {idx}")
                registered_specs[fid] = entry.spec_hash
                holdout_states[fid] = "UNSEALED"
            else:
                if fid not in registered_specs:
                    errors.append(f"{entry.event_type} before PREREG_LOCK for {fid!r} at seq {idx}")
                elif entry.spec_hash != registered_specs[fid]:
                    errors.append(f"spec_hash mismatch at seq {idx} for {fid!r}")

                if entry.event_type == "HOLDOUT_SEAL":
                    if holdout_states.get(fid) != "UNSEALED":
                        errors.append(f"invalid HOLDOUT_SEAL transition at seq {idx} for {fid!r}")
                    holdout_states[fid] = "SEALED"
                elif entry.event_type == "HOLDOUT_UNLOCK":
                    if holdout_states.get(fid) != "SEALED":
                        errors.append(f"HOLDOUT_UNLOCK without active HOLDOUT_SEAL at seq {idx} for {fid!r}")
                    holdout_states[fid] = "UNLOCKED"
                elif entry.event_type == "HOLDOUT_RESULT":
                    if holdout_states.get(fid) != "UNLOCKED":
                        errors.append(f"HOLDOUT_RESULT recorded without HOLDOUT_UNLOCK at seq {idx} for {fid!r}")

            expected_prev = entry.entry_hash

        return LedgerVerification(
            ok=len(errors) == 0,
            n_entries=len(self._entries),
            head_hash=self.head_hash,
            errors=tuple(errors),
        )

    def assert_valid(self) -> None:
        """Raise ValueError if ledger verification fails."""
        res = self.verify()
        if not res.ok:
            raise ValueError("PreRegLedger verification failed: " + "; ".join(res.errors))

    def save(self, path: str | Path) -> Path:
        """Persist ledger to UTF-8 JSONL with Unix LF line endings."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for entry in self._entries:
                fh.write(canonical_json(entry.to_dict()) + "\n")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> PreRegLedger:
        """Load ledger from a JSONL file."""
        in_path = Path(path)
        entries: list[LedgerEntry] = []
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    entries.append(LedgerEntry.from_dict(json.loads(stripped)))
        return cls(entries)


def load_ledger_flexible(path: str | Path) -> PreRegLedger:
    """Load a PreRegLedger from JSONL, a JSON array, a single entry object, or {'entries': [...]}."""
    in_path = Path(path)
    raw_text = in_path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        return PreRegLedger([])

    try:
        parsed: Any = json.loads(stripped)
    except json.JSONDecodeError:
        entries: list[LedgerEntry] = []
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            item = line.strip()
            if not item:
                continue
            try:
                obj = json.loads(item)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {idx}: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {idx}, got {type(obj).__name__}")
            entries.append(LedgerEntry.from_dict(obj))
        return PreRegLedger(entries)

    if isinstance(parsed, list):
        return PreRegLedger([LedgerEntry.from_dict(item) for item in parsed])
    if isinstance(parsed, dict):
        if "entries" in parsed and isinstance(parsed["entries"], list):
            return PreRegLedger([LedgerEntry.from_dict(item) for item in parsed["entries"]])
        if "seq" in parsed and "entry_hash" in parsed:
            return PreRegLedger([LedgerEntry.from_dict(parsed)])
    raise ValueError("Unsupported ledger JSON structure: expected JSONL, a list of entries, or {'entries': [...]}.")
