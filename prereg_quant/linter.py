"""Standalone AST + regex static anti-leakage linter for quantitative research code."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RULE_SEVERITY: dict[str, str] = {
    "SHIFT1_LATENCY_RISK": "WARNING",
    "PNL_CLIP_TRAP": "ERROR",
    "EXCHANGE_CAL_MISSING_START": "ERROR",
    "HOLDOUT_DATE_LITERAL": "WARNING",
    "SECRET_LEAK": "ERROR",
    "SYNTAX_ERROR": "ERROR",
}

SKIP_DIRS = frozenset(
    {
        "__pycache__",
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        "build",
        "dist",
    }
)

_LATENCY_IDENT_RE = re.compile(
    r"(?:^|_)(?:sig|signal|signals|wt|weight|weights|w|pos|position|positions|"
    r"ret|rets|return|returns|pnl|r_net|r_gross|exposure|alpha|hold|holding)(?:$|_|\d)",
    re.I,
)
_PNL_CLIP_RE = re.compile(r"(?:pnl|ret|return|equity|r_net|r_gross)", re.I)
_HOLDOUT_DATE_RE = re.compile(
    r"(?<!\d)(?:202[1-9]|20[3-9]\d)-(?:(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?)?(?!\d)"
)
_LATENCY_OK_RE = re.compile(r"#[^\n]*\blatency-ok\b", re.I)
_HOLDOUT_SEALED_RE = re.compile(r"#[^\n]*\bholdout-sealed\b", re.I)
_CONFIRM_LOCK_RE = re.compile(r"\bconfirm_lock\b")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{16,}")),
    ("github_pat", re.compile(r"(?<![A-Za-z0-9_])ghp_[A-Za-z0-9]{16,}")),
    ("aws_access_key", re.compile(r"(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}")),
    ("telegram_bot_token", re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")),
)


@dataclass(frozen=True)
class LintFinding:
    """Single deterministic anti-leakage lint finding."""

    file: str
    line: int
    col: int
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class LintReport:
    """Aggregated lint report across one file or a directory tree."""

    target: str
    files_scanned: int
    findings: tuple[LintFinding, ...]
    strict: bool = False

    @property
    def n_errors(self) -> int:
        return sum(1 for f in self.findings if f.severity == "ERROR")

    @property
    def n_warnings(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARNING")

    @property
    def ok(self) -> bool:
        if self.strict:
            return self.n_errors == 0 and self.n_warnings == 0
        return self.n_errors == 0

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "files_scanned": self.files_scanned,
            "strict": self.strict,
            "ok": self.ok,
            "counts": {
                "total": len(self.findings),
                "errors": self.n_errors,
                "warnings": self.n_warnings,
            },
            "findings": [f.to_dict() for f in self.findings],
        }


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _collect_identifiers_and_keys(node: ast.AST) -> list[str]:
    """Collect variable, attribute, and constant string-subscript names in an AST subtree."""
    tokens: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            tokens.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            tokens.append(sub.attr)
        elif isinstance(sub, ast.Subscript):
            key = _const_str(sub.slice)
            if key is not None:
                tokens.append(key)
    return tokens


def _is_shift_one_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if not (isinstance(node.func, ast.Attribute) and node.func.attr == "shift"):
        return False
    if node.args:
        arg0 = node.args[0]
        return isinstance(arg0, ast.Constant) and arg0.value == 1
    for kw in node.keywords:
        if kw.arg == "periods":
            return isinstance(kw.value, ast.Constant) and kw.value.value == 1
    return True


def _contains_shift_one(node: ast.AST) -> ast.Call | None:
    for sub in ast.walk(node):
        if _is_shift_one_call(sub):
            assert isinstance(sub, ast.Call)
            return sub
    return None


def _line_has_marker(lines: list[str], start_line: int, end_line: int, pattern: re.Pattern[str]) -> bool:
    lo = max(1, start_line - 1)
    hi = min(len(lines), end_line)
    for idx in range(lo, hi + 1):
        if pattern.search(lines[idx - 1]):
            return True
    return False


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return AST node ids of module, class, and function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
    return ids


def _check_shift1_latency(tree: ast.AST, lines: list[str], rel_path: str) -> list[LintFinding]:
    findings: list[LintFinding] = []
    reported_keys: set[tuple[int, int]] = set()

    def maybe_report(shift_node: ast.Call, expr_node: ast.AST, extra_tokens: list[str]) -> None:
        key = (shift_node.lineno, shift_node.col_offset)
        if key in reported_keys:
            return
        tokens = _collect_identifiers_and_keys(expr_node) + extra_tokens
        if not any(_LATENCY_IDENT_RE.search(tok) for tok in tokens):
            return
        end_ln = getattr(expr_node, "end_lineno", None) or shift_node.lineno
        if _line_has_marker(lines, min(shift_node.lineno, expr_node.lineno), end_ln, _LATENCY_OK_RE):
            return
        reported_keys.add(key)
        findings.append(
            LintFinding(
                file=rel_path,
                line=shift_node.lineno,
                col=shift_node.col_offset + 1,
                rule="SHIFT1_LATENCY_RISK",
                severity=RULE_SEVERITY["SHIFT1_LATENCY_RISK"],
                message=".shift(1) used in signal/weight/return multiplication without '# latency-ok'",
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            target_tokens: list[str] = []
            for target in node.targets:
                target_tokens.extend(_collect_identifiers_and_keys(target))
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                    sh = _contains_shift_one(sub)
                    if sh is not None:
                        maybe_report(sh, sub, target_tokens)
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "mul":
                    sh = _contains_shift_one(sub)
                    if sh is not None:
                        maybe_report(sh, sub, target_tokens)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            sh = _contains_shift_one(node)
            if sh is not None:
                maybe_report(sh, node, [])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "mul":
            sh = _contains_shift_one(node)
            if sh is not None:
                maybe_report(sh, node, [])
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Mult):
            sh = _contains_shift_one(node.value)
            if sh is not None:
                maybe_report(sh, node, _collect_identifiers_and_keys(node.target))
    return findings


def _check_pnl_clip(tree: ast.AST, rel_path: str) -> list[LintFinding]:
    findings: list[LintFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target_node: ast.AST | None = None
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "clip"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in {"np", "numpy"}
        ):
            if node.args:
                target_node = node.args[0]
            else:
                for kw in node.keywords:
                    if kw.arg == "a":
                        target_node = kw.value
                        break
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "clip":
            target_node = node.func.value
        if target_node is None:
            continue
        tokens = _collect_identifiers_and_keys(target_node)
        matched = [tok for tok in tokens if _PNL_CLIP_RE.search(tok)]
        if matched:
            findings.append(
                LintFinding(
                    file=rel_path,
                    line=node.lineno,
                    col=node.col_offset + 1,
                    rule="PNL_CLIP_TRAP",
                    severity=RULE_SEVERITY["PNL_CLIP_TRAP"],
                    message=f".clip() applied to PnL/return/equity identifier '{matched[0]}'",
                )
            )
    return findings


def _has_explicit_start(call: ast.Call, min_pos: int) -> bool:
    if any(kw.arg == "start" for kw in call.keywords):
        return True
    return len(call.args) >= min_pos


def _is_get_calendar_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (isinstance(fn, ast.Name) and fn.id == "get_calendar") or (
        isinstance(fn, ast.Attribute) and fn.attr == "get_calendar"
    )


def _check_exchange_calendar(tree: ast.AST, source: str, rel_path: str) -> list[LintFinding]:
    findings: list[LintFinding] = []
    if not re.search(r"\b(?:exchange_calendars|get_calendar)\b", source):
        return findings

    bad_cal_vars: set[str] = set()
    good_cal_vars: set[str] = set()
    reported: set[tuple[int, int]] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if _is_get_calendar_call(node.value):
                assert isinstance(node.value, ast.Call)
                if _has_explicit_start(node.value, min_pos=2):
                    good_cal_vars.add(node.targets[0].id)
                else:
                    bad_cal_vars.add(node.targets[0].id)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _is_get_calendar_call(node) and not _has_explicit_start(node, min_pos=2):
            key = (node.lineno, node.col_offset)
            if key not in reported:
                reported.add(key)
                findings.append(
                    LintFinding(
                        file=rel_path,
                        line=node.lineno,
                        col=node.col_offset + 1,
                        rule="EXCHANGE_CAL_MISSING_START",
                        severity=RULE_SEVERITY["EXCHANGE_CAL_MISSING_START"],
                        message="get_calendar() missing explicit start= (defaults to rolling 20-year window)",
                    )
                )
        elif isinstance(node.func, ast.Attribute) and node.func.attr in {"sessions_in_range", "schedule"}:
            recv = node.func.value
            if _is_get_calendar_call(recv):
                assert isinstance(recv, ast.Call)
                if not _has_explicit_start(recv, min_pos=2):
                    # Already reported on the chained get_calendar() call.
                    continue
            elif isinstance(recv, ast.Name) and recv.id in bad_cal_vars and recv.id not in good_cal_vars:
                key = (node.lineno, node.col_offset)
                if key not in reported:
                    reported.add(key)
                    findings.append(
                        LintFinding(
                            file=rel_path,
                            line=node.lineno,
                            col=node.col_offset + 1,
                            rule="EXCHANGE_CAL_MISSING_START",
                            severity=RULE_SEVERITY["EXCHANGE_CAL_MISSING_START"],
                            message=(
                                f".{node.func.attr}() called on calendar '{recv.id}' "
                                "initialized without explicit start="
                            ),
                        )
                    )
                continue

            if not node.args and not any(kw.arg == "start" for kw in node.keywords):
                key = (node.lineno, node.col_offset)
                if key not in reported:
                    reported.add(key)
                    findings.append(
                        LintFinding(
                            file=rel_path,
                            line=node.lineno,
                            col=node.col_offset + 1,
                            rule="EXCHANGE_CAL_MISSING_START",
                            severity=RULE_SEVERITY["EXCHANGE_CAL_MISSING_START"],
                            message=f".{node.func.attr}() missing explicit start= argument",
                        )
                    )
    return findings


def _check_holdout_dates(tree: ast.AST, source: str, lines: list[str], rel_path: str) -> list[LintFinding]:
    if _CONFIRM_LOCK_RE.search(source) or _HOLDOUT_SEALED_RE.search(source):
        return []
    doc_ids = _docstring_node_ids(tree)
    findings: list[LintFinding] = []
    seen: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                continue
            for match in _HOLDOUT_DATE_RE.finditer(node.value):
                end_ln = getattr(node, "end_lineno", None) or node.lineno
                if _line_has_marker(lines, node.lineno, end_ln, _HOLDOUT_SEALED_RE):
                    continue
                token = match.group(0)
                key = (node.lineno, token)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    LintFinding(
                        file=rel_path,
                        line=node.lineno,
                        col=node.col_offset + 1,
                        rule="HOLDOUT_DATE_LITERAL",
                        severity=RULE_SEVERITY["HOLDOUT_DATE_LITERAL"],
                        message=f"Holdout-period date literal '{token}' without '# holdout-sealed' or confirm_lock",
                    )
                )
    return findings


def _check_secrets(lines: list[str], rel_path: str) -> list[LintFinding]:
    findings: list[LintFinding] = []
    for lineno, line in enumerate(lines, start=1):
        for label, pattern in _SECRET_PATTERNS:
            match = pattern.search(line)
            if match:
                findings.append(
                    LintFinding(
                        file=rel_path,
                        line=lineno,
                        col=match.start() + 1,
                        rule="SECRET_LEAK",
                        severity=RULE_SEVERITY["SECRET_LEAK"],
                        message=f"Potential {label} credential literal detected",
                    )
                )
    return findings


def lint_source(source: str, filename: str = "<memory>") -> list[LintFinding]:
    """Run all static anti-leakage rules against Python source text."""
    lines = source.splitlines()
    findings: list[LintFinding] = []
    findings.extend(_check_secrets(lines, filename))
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        findings.append(
            LintFinding(
                file=filename,
                line=exc.lineno or 1,
                col=exc.offset or 1,
                rule="SYNTAX_ERROR",
                severity=RULE_SEVERITY["SYNTAX_ERROR"],
                message=f"SyntaxError: {exc.msg}",
            )
        )
        return sorted(findings, key=lambda f: (f.file, f.line, f.col, f.rule))

    findings.extend(_check_shift1_latency(tree, lines, filename))
    findings.extend(_check_pnl_clip(tree, filename))
    findings.extend(_check_exchange_calendar(tree, source, filename))
    findings.extend(_check_holdout_dates(tree, source, lines, filename))
    return sorted(findings, key=lambda f: (f.file, f.line, f.col, f.rule))


def _iter_python_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for path in sorted(target.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


def lint_file(path: str | Path, *, base: Path | None = None) -> list[LintFinding]:
    """Lint a single Python file on disk."""
    file_path = Path(path)
    if base is not None:
        try:
            rel = file_path.relative_to(base).as_posix()
        except ValueError:
            rel = file_path.as_posix()
    else:
        rel = file_path.name
    source = file_path.read_text(encoding="utf-8", errors="replace")
    return lint_source(source, filename=rel)


def lint_path(target: str | Path, *, strict: bool = False) -> LintReport:
    """Lint a Python file or directory tree and return a structured LintReport."""
    target_path = Path(target)
    if not target_path.exists():
        raise FileNotFoundError(f"Path does not exist: {target_path}")
    files = _iter_python_files(target_path)
    base = target_path.parent if target_path.is_file() else target_path
    all_findings: list[LintFinding] = []
    for file_path in files:
        all_findings.extend(lint_file(file_path, base=base))
    return LintReport(
        target=target_path.as_posix(),
        files_scanned=len(files),
        findings=tuple(all_findings),
        strict=strict,
    )
