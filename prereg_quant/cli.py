"""Command-line interface for prereg-quant anti-leakage linting and ledger verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from prereg_quant.linter import lint_path
from prereg_quant.lock import LedgerEntry, PreRegLedger

CLI_VERSION = "0.2.0"


def _load_ledger_flexible(path: Path) -> PreRegLedger:
    """Load a PreRegLedger from JSONL (PreRegLedger.save) or standard JSON (list or {'entries': [...]})."""
    raw_text = path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        return PreRegLedger([])

    # Try standard JSON first (supports single-object JSON, array of entries, or {"entries": [...]})
    try:
        parsed: Any = json.loads(stripped)
    except json.JSONDecodeError:
        # Fall back to JSONL (one entry object per non-empty line)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prereg-quant",
        description="Pre-registered quantitative strategy anti-leakage linter and audit-ledger verifier.",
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
