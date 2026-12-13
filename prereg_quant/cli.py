"""Command-line interface for prereg-quant linting, ledger verification, OpenTimestamps anchoring, and death-map diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from prereg_quant.death_map import (
    format_death_map_markdown,
    load_death_archive,
    resolve_default_death_archive,
    summarize_death_map,
)
from prereg_quant.linter import lint_path
from prereg_quant.lock import PreRegLedger, load_ledger_flexible
from prereg_quant.ots import (
    compute_ledger_head_digest,
    make_offline_dry_run_stamp,
    save_stamp_receipt,
    stamp_digest_opentimestamps,
    verify_stamp_binding,
)

CLI_VERSION = "0.3.0"


def _load_ledger_flexible(path: Path) -> PreRegLedger:
    """Load a PreRegLedger from JSONL (PreRegLedger.save) or standard JSON (list or {'entries': [...]})."""
    return load_ledger_flexible(path)


def _cmd_lint(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        msg = f"Path does not exist: {target}"
        if args.as_json:
            print(json.dumps({"target": target.as_posix(), "ok": False, "error": msg}, indent=2))
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    report = lint_path(target, strict=args.strict)
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for finding in report.findings:
            print(
                f"[{finding.severity}] {finding.file}:{finding.line}:{finding.col} "
                f"{finding.rule}: {finding.message}"
            )
        status = "PASS" if report.ok else "FAIL"
        print(
            f"Scanned {report.files_scanned} file(s): "
            f"{report.n_errors} error(s), {report.n_warnings} warning(s) -> {status}"
        )
    return 0 if report.ok else 1


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        msg = f"Ledger file does not exist: {ledger_path}"
        if args.as_json:
            print(json.dumps({"file": ledger_path.as_posix(), "ok": False, "errors": [msg]}, indent=2))
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    try:
        ledger = _load_ledger_flexible(ledger_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        msg = f"Failed to load ledger: {exc}"
        if args.as_json:
            print(json.dumps({"file": ledger_path.as_posix(), "ok": False, "errors": [msg]}, indent=2))
        else:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    ver = ledger.verify()
    if args.as_json:
        payload = {
            "file": ledger_path.as_posix(),
            "ok": ver.ok,
            "n_entries": ver.n_entries,
            "head_hash": ver.head_hash,
            "errors": list(ver.errors),
        }
        print(json.dumps(payload, indent=2))
    else:
        if ver.ok:
            print(f"OK: verified {ver.n_entries} ledger entr{'y' if ver.n_entries == 1 else 'ies'} (head={ver.head_hash[:16]}...)")
        else:
            print(f"FAIL: ledger integrity check failed with {len(ver.errors)} error(s):")
            for err in ver.errors:
                print(f"  - {err}")
    return 0 if ver.ok else 1


def _cmd_stamp(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger_path)
    if not ledger_path.exists():
        msg = f"Ledger file does not exist: {ledger_path}"
        if args.as_json:
            print(json.dumps({"file": ledger_path.as_posix(), "ok": False, "error": msg}, indent=2))
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    try:
        ledger = _load_ledger_flexible(ledger_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        msg = f"Failed to load ledger: {exc}"
        if args.as_json:
            print(json.dumps({"file": ledger_path.as_posix(), "ok": False, "error": msg}, indent=2))
        else:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    ver = ledger.verify()
    if not ver.ok:
        msg = "Refusing to stamp invalid ledger: " + "; ".join(ver.errors)
        if args.as_json:
            print(
                json.dumps(
                    {"file": ledger_path.as_posix(), "ok": False, "errors": list(ver.errors), "error": msg},
                    indent=2,
                )
            )
        else:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    digest_hex = compute_ledger_head_digest(ledger)
    try:
        if args.offline_dry_run:
            stamp = make_offline_dry_run_stamp(digest_hex)
        else:
            stamp = stamp_digest_opentimestamps(digest_hex)
    except (RuntimeError, OSError, ValueError) as exc:
        msg = f"Failed to anchor digest: {exc}"
        if args.as_json:
            print(json.dumps({"file": ledger_path.as_posix(), "ok": False, "error": msg}, indent=2))
        else:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    saved_path: Path | None = None
    if args.out:
        saved_path = save_stamp_receipt(stamp, args.out)

    if args.as_json:
        payload: dict[str, Any] = {
            "ok": True,
            "ledger_file": ledger_path.as_posix(),
            "receipt": stamp.to_dict(),
        }
        if saved_path is not None:
            payload["receipt_file"] = saved_path.as_posix()
        print(json.dumps(payload, indent=2))
    else:
        dest = f" -> {saved_path.as_posix()}" if saved_path is not None else ""
        print(
            f"OK: stamped digest {stamp.digest_hex[:16]}... "
            f"(status={stamp.status}, calendar={stamp.calendar_url}){dest}"
        )
    return 0


def _cmd_verify_stamp(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger_path)
    receipt_path = Path(args.receipt_path)
    missing_paths = [p for p in (ledger_path, receipt_path) if not p.exists()]
    if missing_paths:
        msg = f"File does not exist: {missing_paths[0]}"
        if args.as_json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "ledger_file": ledger_path.as_posix(),
                        "receipt_file": receipt_path.as_posix(),
                        "message": msg,
                    },
                    indent=2,
                )
            )
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    ok, message = verify_stamp_binding(ledger_path, receipt_path)
    if args.as_json:
        print(
            json.dumps(
                {
                    "ok": ok,
                    "ledger_file": ledger_path.as_posix(),
                    "receipt_file": receipt_path.as_posix(),
                    "message": message,
                },
                indent=2,
            )
        )
    else:
        if ok:
            print(message)
        else:
            print(f"FAIL: {message}")
    return 0 if ok else 1


def _cmd_death_map(args: argparse.Namespace) -> int:
    csv_target = resolve_default_death_archive() if args.csv_path is None else Path(args.csv_path)
    if not csv_target.exists():
        msg = f"Death-archive CSV does not exist: {csv_target}"
        if args.as_json:
            print(json.dumps({"file": csv_target.as_posix(), "ok": False, "error": msg}, indent=2))
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    try:
        records = load_death_archive(csv_target)
        summary = summarize_death_map(records)
    except (OSError, ValueError, KeyError) as exc:
        msg = f"Failed to analyze death archive: {exc}"
        if args.as_json:
            print(json.dumps({"file": csv_target.as_posix(), "ok": False, "error": msg}, indent=2))
        else:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_death_map_markdown(summary), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prereg-quant",
        description=(
            "Pre-registered quantitative strategy anti-leakage linter, "
            "audit-ledger verifier, OpenTimestamps anchor, and death-map analyzer."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {CLI_VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    lint_parser = subparsers.add_parser(
        "lint",
        help="Run AST + regex static anti-leakage checks on a Python file or directory.",
    )
    lint_parser.add_argument("path", help="Python file or directory to scan.")
    lint_parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARNING findings as failures (non-zero exit code).",
    )
    lint_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    lint_parser.set_defaults(handler=_cmd_lint)

    verify_parser = subparsers.add_parser(
        "verify-ledger",
        help="Verify SHA-256 hash-chain integrity and holdout lifecycle of a PreRegLedger file.",
    )
    verify_parser.add_argument("ledger", help="Path to a PreRegLedger JSON or JSONL file.")
    verify_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    verify_parser.set_defaults(handler=_cmd_verify_ledger)

    stamp_parser = subparsers.add_parser(
        "stamp",
        help="Anchor a verified PreRegLedger SHA-256 head digest via OpenTimestamps.",
    )
    stamp_parser.add_argument("ledger_path", help="Path to a PreRegLedger JSON or JSONL file.")
    stamp_parser.add_argument(
        "--out",
        default=None,
        help="Optional output path to save the JSON OpenTimestamps receipt.",
    )
    stamp_parser.add_argument(
        "--offline-dry-run",
        action="store_true",
        help="Generate a deterministic offline dry-run receipt without network calls.",
    )
    stamp_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    stamp_parser.set_defaults(handler=_cmd_stamp)

    verify_stamp_parser = subparsers.add_parser(
        "verify-stamp",
        help="Verify that a PreRegLedger matches a saved OpenTimestamps receipt.",
    )
    verify_stamp_parser.add_argument("ledger_path", help="Path to a PreRegLedger JSON or JSONL file.")
    verify_stamp_parser.add_argument("receipt_path", help="Path to a saved OpenTimestamps JSON receipt.")
    verify_stamp_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    verify_stamp_parser.set_defaults(handler=_cmd_verify_stamp)

    death_map_parser = subparsers.add_parser(
        "death-map",
        help="Compute empirical survival/death-taxonomy diagnostics on a falsification archive CSV.",
    )
    death_map_parser.add_argument(
        "csv_path",
        nargs="?",
        default=None,
        help="Optional CSV path (defaults to bundled data/deathdiag_180_anonymized.csv).",
    )
    death_map_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    death_map_parser.set_defaults(handler=_cmd_death_map)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
