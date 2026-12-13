"""Stdlib-only OpenTimestamps client and cryptographic ledger anchoring receipts."""

from __future__ import annotations

import base64
import binascii
import datetime as _dt
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from prereg_quant.lock import PreRegLedger, load_ledger_flexible, sha256_hex

DEFAULT_OTS_CALENDARS: tuple[str, ...] = (
    "https://a.pool.opentimestamps.org/digest",
    "https://b.pool.opentimestamps.org/digest",
)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

OtsFetcher = Callable[[str, bytes, float], bytes]


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_digest_hex(digest_hex: str) -> str:
    if not isinstance(digest_hex, str) or not _HEX64_RE.fullmatch(digest_hex):
        raise ValueError(f"Expected a 64-character hexadecimal SHA-256 digest, got {digest_hex!r}.")
    return digest_hex.lower()


def _decode_nonempty_b64(ots_bytes_b64: str) -> bytes:
    if not isinstance(ots_bytes_b64, str) or not ots_bytes_b64.strip():
        raise ValueError("OpenTimestamps proof bytes (ots_bytes_b64) must be a non-empty base64 string.")
    try:
        raw = base64.b64decode(ots_bytes_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 encoding in ots_bytes_b64: {exc}") from exc
    if not raw:
        raise ValueError("Decoded OpenTimestamps proof bytes must be non-empty.")
    return raw


@dataclass(frozen=True)
class LedgerStamp:
    """Receipt binding a PreRegLedger SHA-256 head digest to an OpenTimestamps calendar proof."""

    digest_hex: str
    calendar_url: str
    ots_bytes_b64: str
    submitted_utc: str
    status: str

    def to_dict(self) -> dict[str, str]:
        return {
            "digest_hex": self.digest_hex,
            "calendar_url": self.calendar_url,
            "ots_bytes_b64": self.ots_bytes_b64,
            "submitted_utc": self.submitted_utc,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerStamp:
        required = ("digest_hex", "calendar_url", "ots_bytes_b64", "submitted_utc", "status")
        missing = [field for field in required if field not in data]
        if missing:
            raise ValueError(f"Stamp receipt missing required field(s): {', '.join(missing)}")
        digest_hex = _validate_digest_hex(str(data["digest_hex"]))
        return cls(
            digest_hex=digest_hex,
            calendar_url=str(data["calendar_url"]),
            ots_bytes_b64=str(data["ots_bytes_b64"]),
            submitted_utc=str(data["submitted_utc"]),
            status=str(data["status"]),
        )


def compute_ledger_head_digest(ledger_or_path: PreRegLedger | str | Path | bytes | bytearray) -> str:
    """Return the 64-char SHA-256 head digest for a PreRegLedger, ledger file path, or raw bytes."""
    if isinstance(ledger_or_path, PreRegLedger):
        return _validate_digest_hex(ledger_or_path.head_hash)
    if isinstance(ledger_or_path, (bytes, bytearray)):
        return sha256_hex(bytes(ledger_or_path))
    if isinstance(ledger_or_path, (str, Path)):
        ledger = load_ledger_flexible(Path(ledger_or_path))
        return _validate_digest_hex(ledger.head_hash)
    raise TypeError(
        "Expected PreRegLedger, str/Path to a ledger file, or raw bytes; "
        f"got {type(ledger_or_path).__name__}."
    )


def _default_ots_fetcher(url: str, digest_bytes: bytes, timeout_s: float) -> bytes:
    req = urllib.request.Request(
        url,
        data=digest_bytes,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/vnd.opentimestamps.v1",
            "User-Agent": "prereg-quant-ots/0.3.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status_code = getattr(resp, "status", 200)
        if status_code != 200:
            raise RuntimeError(f"HTTP {status_code} from {url}")
        return bytes(resp.read())


def stamp_digest_opentimestamps(
    digest_hex: str,
    calendars: tuple[str, ...] = DEFAULT_OTS_CALENDARS,
    timeout_s: float = 10.0,
    fetcher: OtsFetcher | None = None,
) -> LedgerStamp:
    """Submit a 32-byte SHA-256 digest to OpenTimestamps calendar servers and return a LedgerStamp."""
    normalized = _validate_digest_hex(digest_hex)
    if not calendars:
        raise ValueError("At least one OpenTimestamps calendar URL must be provided.")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive.")

    digest_bytes = bytes.fromhex(normalized)
    fetch_fn = fetcher if fetcher is not None else _default_ots_fetcher
    errors: list[str] = []

    for calendar_url in calendars:
        try:
            proof_bytes = fetch_fn(calendar_url, digest_bytes, timeout_s)
        except Exception as exc:
            errors.append(f"{calendar_url}: {exc}")
            continue
        if not isinstance(proof_bytes, (bytes, bytearray)) or len(proof_bytes) == 0:
            errors.append(f"{calendar_url}: empty proof payload returned")
            continue
        encoded = base64.b64encode(bytes(proof_bytes)).decode("ascii")
        return LedgerStamp(
            digest_hex=normalized,
            calendar_url=calendar_url,
            ots_bytes_b64=encoded,
            submitted_utc=_utc_now_iso(),
            status="pending_bitcoin_confirmation",
        )

    raise RuntimeError("All OpenTimestamps calendars failed: " + "; ".join(errors))


def make_offline_dry_run_stamp(digest_hex: str) -> LedgerStamp:
    """Construct a deterministic offline dry-run receipt without making network requests."""
    normalized = _validate_digest_hex(digest_hex)
    payload = b"OTS_OFFLINE_DRY_RUN:" + bytes.fromhex(normalized)
    return LedgerStamp(
        digest_hex=normalized,
        calendar_url="offline://dry-run",
        ots_bytes_b64=base64.b64encode(payload).decode("ascii"),
        submitted_utc=_utc_now_iso(),
        status="offline_dry_run",
    )


def save_stamp_receipt(stamp: LedgerStamp, out_path: str | Path) -> Path:
    """Write a LedgerStamp receipt as UTF-8 JSON with Unix LF line endings."""
    _validate_digest_hex(stamp.digest_hex)
    _decode_nonempty_b64(stamp.ots_bytes_b64)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(stamp.to_dict(), indent=2, sort_keys=True) + "\n"
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


def load_stamp_receipt(receipt_path: str | Path) -> LedgerStamp:
    """Load and structurally validate a LedgerStamp JSON receipt from disk."""
    in_path = Path(receipt_path)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in stamp receipt, got {type(raw).__name__}.")
    return LedgerStamp.from_dict(raw)


def verify_stamp_binding(
    ledger_or_path: PreRegLedger | str | Path | bytes | bytearray,
    receipt_path: str | Path,
) -> tuple[bool, str]:
    """Verify ledger integrity (if ledger/path), head digest equality, and non-empty OTS proof bytes."""
    r_path = Path(receipt_path)
    if not r_path.exists():
        return False, f"Stamp receipt file does not exist: {r_path}"

    try:
        receipt = load_stamp_receipt(r_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"Failed to load stamp receipt: {exc}"

    try:
        proof_bytes = _decode_nonempty_b64(receipt.ots_bytes_b64)
    except ValueError as exc:
        return False, f"Invalid stamp proof payload: {exc}"

    if isinstance(ledger_or_path, PreRegLedger):
        ver = ledger_or_path.verify()
        if not ver.ok:
            return False, "Ledger integrity check failed: " + "; ".join(ver.errors)
        actual_digest = ledger_or_path.head_hash.lower()
    elif isinstance(ledger_or_path, (bytes, bytearray)):
        actual_digest = sha256_hex(bytes(ledger_or_path)).lower()
    elif isinstance(ledger_or_path, (str, Path)):
        l_path = Path(ledger_or_path)
        if not l_path.exists():
            return False, f"Ledger file does not exist: {l_path}"
        try:
            ledger = load_ledger_flexible(l_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return False, f"Failed to load ledger: {exc}"
        ver = ledger.verify()
        if not ver.ok:
            return False, "Ledger integrity check failed: " + "; ".join(ver.errors)
        actual_digest = ledger.head_hash.lower()
    else:
        return False, f"Unsupported ledger_or_path type: {type(ledger_or_path).__name__}"

    if actual_digest != receipt.digest_hex.lower():
        return (
            False,
            f"Digest mismatch: ledger head {actual_digest} != receipt digest {receipt.digest_hex.lower()}",
        )

    return (
        True,
        f"OK: receipt bound to digest {actual_digest[:16]}... "
        f"(status={receipt.status}, calendar={receipt.calendar_url}, proof_bytes={len(proof_bytes)})",
    )
