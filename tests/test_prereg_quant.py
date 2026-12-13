"""Comprehensive test suite for prereg_quant (lock, gates, prop_mc, anonymized dataset)."""

from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prereg_quant import (  # noqa: E402
    DEFAULT_OTS_CALENDARS,
    LedgerStamp,
    LintFinding,
    LintReport,
    PreRegLedger,
    PreRegSpec,
    PropRules,
    RULE_SEVERITY,
    __version__,
    canonical_json,
    causal_latency_check,
    clock_alignment_scan,
    compute_ledger_head_digest,
    fee_per_1k_max_dd,
    fill_shift_sensitivity,
    format_death_map_markdown,
    hansen_spa,
    harvey_liu_threshold,
    lint_file,
    lint_path,
    lint_source,
    load_death_archive,
    load_stamp_receipt,
    lock_spec,
    save_stamp_receipt,
    sha256_hex,
    simulate_prop_lifecycle,
    simulate_stage,
    stamp_digest_opentimestamps,
    static_vs_dynamic_decomposition,
    stationary_bootstrap_indices,
    summarize_death_map,
    verify_stamp_binding,
)
from prereg_quant.cli import main as cli_main  # noqa: E402


# --------------------------------------------------------------------------- lock & ledger tests


def test_canonical_json_and_lock_hash_determinism() -> None:
    d1 = {"b": [1, 2, {"y": 3.0, "x": -0.0}], "a": "alpha"}
    d2 = {"a": "alpha", "b": [1, 2, {"x": 0.0, "y": 3.0}]}
    assert canonical_json(d1) == canonical_json(d2)
    assert lock_spec(d1) == lock_spec(d2)
    with pytest.raises(ValueError):
        canonical_json({"bad": float("nan")})


def test_ledger_tamper_detection_and_persistence(tmp_path: Path) -> None:
    ledger = PreRegLedger()
    spec = PreRegSpec(
        family_id="FAM_TEST_01",
        hypothesis="Test hypothesis",
        universe=["SYM_A"],
        discovery_window=("2015-01-01", "2020-12-31"),
        holdout_window=("2021-01-01", "2025-12-31"),  # holdout-sealed
        cells=[{"k": 1}, {"k": 2}],
        cost_model={"rt_bp": 2.0},
    )
    ledger.register_family("FAM_TEST_01", spec, timestamp_utc="2026-01-01T00:00:00Z")  # holdout-sealed
    ledger.seal_holdout("FAM_TEST_01", "2021-01-01", "2025-12-31", "sha256:abc", timestamp_utc="2026-01-01T00:01:00Z")  # holdout-sealed
    ledger.record_evaluation("FAM_TEST_01", "DISCOVERY", {"z1": 1.45}, timestamp_utc="2026-01-01T00:02:00Z")  # holdout-sealed

    assert ledger.verify().ok is True

    out_file = ledger.save(tmp_path / "ledger.jsonl")
    raw_bytes = out_file.read_bytes()
    assert b"\r\n" not in raw_bytes

    reloaded = PreRegLedger.load(out_file)
    assert reloaded.verify().ok is True

    # Tamper payload in file and reload
    tampered_text = raw_bytes.decode("utf-8").replace("1.45", "3.99")
    tampered_file = tmp_path / "tampered.jsonl"
    tampered_file.write_text(tampered_text, encoding="utf-8", newline="\n")
    tampered = PreRegLedger.load(tampered_file)
    ver = tampered.verify()
    assert ver.ok is False
    assert any("tamper" in err for err in ver.errors)


def test_ledger_holdout_seal_unlock_audit_trail() -> None:
    ledger = PreRegLedger()
    ledger.register_family("FAM_H", {"cells": 3})

    # Cannot record HOLDOUT result before sealing and unlocking
    with pytest.raises(PermissionError):
        ledger.record_evaluation("FAM_H", "HOLDOUT", {"t": 2.5})

    ledger.seal_holdout("FAM_H", "2021-01-01", "2025-12-31", "sha256:data")  # holdout-sealed
    assert ledger.is_holdout_sealed("FAM_H") is True
    assert ledger.is_holdout_unlocked("FAM_H") is False

    with pytest.raises(PermissionError):
        ledger.record_evaluation("FAM_H", "HOLDOUT", {"t": 2.5})

    ledger.unlock_holdout("FAM_H", reason="Discovery SPA z1 >= 2.0", approved_by="auditor")
    assert ledger.is_holdout_unlocked("FAM_H") is True

    # Single-use unlock: cannot unlock twice
    with pytest.raises(ValueError):
        ledger.unlock_holdout("FAM_H", reason="Peek again", approved_by="auditor")

    ledger.record_evaluation("FAM_H", "HOLDOUT", {"t": 2.41})
    assert ledger.verify().ok is True


# --------------------------------------------------------------------------- gates tests


def test_stationary_bootstrap_indices_shape_and_bounds() -> None:
    idx = stationary_bootstrap_indices(n=100, n_reps=50, avg_block=8.0, seed=123, length=60)
    assert idx.shape == (50, 60)
    assert idx.min() >= 0
    assert idx.max() < 100
    idx2 = stationary_bootstrap_indices(n=100, n_reps=50, avg_block=8.0, seed=123, length=60)
    assert np.array_equal(idx, idx2)


def test_hansen_spa_null_calibration_and_planted_edge() -> None:
    rng = np.random.default_rng(7)
    null_mat = rng.normal(0.0, 0.01, size=(600, 12))
    res_null = hansen_spa(null_mat, n_reps=500, avg_block=10.0, seed=7)
    assert res_null.n_periods == 600
    assert res_null.n_models == 12
    assert res_null.p_consistent > 0.05
    assert res_null.z1 < 2.0

    # Plant a strong positive edge in column 3
    edge_mat = null_mat.copy()
    edge_mat[:, 3] += 0.0025
    res_edge = hansen_spa(edge_mat, n_reps=500, avg_block=10.0, seed=7)
    assert res_edge.best_idx == 3
    assert res_edge.p_consistent < 0.01
    assert res_edge.z1 > 2.326


def test_harvey_liu_threshold_monotonicity() -> None:
    t1 = harvey_liu_threshold(1, alpha=0.05, two_sided=True, method="bonferroni")
    t100 = harvey_liu_threshold(100, alpha=0.05, two_sided=True, method="bonferroni")
    t100_bhy = harvey_liu_threshold(100, alpha=0.05, two_sided=True, method="bhy")
    t179_one = harvey_liu_threshold(179, alpha=0.05, two_sided=False, method="bonferroni")
    assert t1 == pytest.approx(1.95996, abs=1e-4)
    assert t100 > t1
    assert t100_bhy > t100
    assert t179_one > 3.40


def test_clock_alignment_scan_detects_shift_and_dst_offset() -> None:
    rng = np.random.default_rng(99)
    ref = rng.normal(0.0, 0.01, size=1000)
    aligned = ref + rng.normal(0.0, 0.001, size=1000)
    res_ok = clock_alignment_scan(aligned, ref, max_lag=5, extra_lags=(-60, 60))
    assert res_ok.passed is True
    assert res_ok.peak_lag == 0
    assert res_ok.margin > 0.5

    # Shift CFD 1 bar relative to ref -> peak_lag != 0
    shifted_1 = np.roll(ref, 1) + rng.normal(0.0, 0.001, size=1000)
    res_1 = clock_alignment_scan(shifted_1, ref, max_lag=5, extra_lags=(-60, 60))
    assert res_1.passed is False
    assert res_1.peak_lag == 1

    # Shift CFD 60 bars (1h DST offset) -> detected via extra_lags
    shifted_60 = np.roll(ref, 60) + rng.normal(0.0, 0.001, size=1000)
    res_60 = clock_alignment_scan(shifted_60, ref, max_lag=5, extra_lags=(-60, 60))
    assert res_60.passed is False
    assert res_60.peak_lag == 60


def test_fill_shift_sensitivity_catches_fragile_fill() -> None:
    rng = np.random.default_rng(11)
    base_good = rng.normal(0.08, 1.0, size=500)
    shift_good = base_good - 0.01
    res_good = fill_shift_sensitivity(base_good, shift_good)
    assert res_good.passed is True

    shift_bad = rng.normal(-0.02, 1.0, size=500)
    res_bad = fill_shift_sensitivity(base_good, shift_bad)
    assert res_bad.passed is False


def test_causal_latency_check_catches_shift1_artifact() -> None:
    rng = np.random.default_rng(17)
    n = 800
    sig = rng.choice([-1.0, 1.0], size=n)

    # Case 1: Only shift(1) works; shift(2) collapses to zero
    ret_s1_only = np.zeros(n)
    ret_s1_only[1:] = 0.003 * sig[:-1] + rng.normal(0.0, 0.01, size=n - 1)
    res_fragile = causal_latency_check(sig, ret_s1_only, min_lag=2)
    assert res_fragile.t_lag1 > 2.0
    assert abs(res_fragile.t_lag2) < 1.28
    assert res_fragile.latency_fragile is True
    assert res_fragile.passed is False

    # Case 2: Persistent multi-bar signal survives at shift(2)
    ret_persistent = np.zeros(n)
    ret_persistent[2:] = 0.0025 * sig[:-2] + rng.normal(0.0, 0.01, size=n - 2)
    res_ok = causal_latency_check(sig, ret_persistent, min_lag=2)
    assert res_ok.t_lag2 > 2.0
    assert res_ok.latency_fragile is False
    assert res_ok.passed is True


def test_static_vs_dynamic_decomposition_additivity_and_dominance() -> None:
    rng = np.random.default_rng(21)
    n = 600
    # Pure static long bias in a drifting market + zero-edge noise timing
    w = 0.8 + 0.2 * rng.choice([-1.0, 1.0], size=(n, 2))
    r = 0.001 + rng.normal(0.0, 0.01, size=(n, 2))
    res_static = static_vs_dynamic_decomposition(w, r)
    assert res_static.static_pnl_share + res_static.dynamic_pnl_share == pytest.approx(1.0, abs=1e-9)
    assert res_static.static_dominated is True
    assert res_static.passed is False

    # Zero-mean dynamic timing skill
    raw_sig = rng.choice([-1.0, 1.0], size=(n, 2))
    raw_sig = raw_sig - raw_sig.mean(axis=0, keepdims=True)
    r_skill = 0.002 * raw_sig + rng.normal(0.0, 0.01, size=(n, 2))
    res_dyn = static_vs_dynamic_decomposition(raw_sig, r_skill)
    assert abs(res_dyn.static_pnl_share) < 0.1
    assert res_dyn.dynamic_t > 2.0
    assert res_dyn.passed is True


# --------------------------------------------------------------------------- prop_mc tests


def test_prop_mc_static_vs_eod_trailing_drawdown() -> None:
    # Deterministic sequence: +4R (+8% at 2% risk) then -6R (-12% giveback from peak, net -4%)
    # Static floor (-10%) survives; EOD trailing floor (+8% - 10% = -2%) busts at -4%!
    daily_r = np.array([2.0, 2.0, -3.0, -3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # Deterministic path with avg_block=1000? Use direct _simulate_paths_vectorized on single path
    from prereg_quant.prop_mc import _simulate_paths_vectorized

    boot = daily_r[None, :]
    res_static = _simulate_paths_vectorized(
        boot,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.10,
        daily_loss_pct=0.08,
        max_loss_pct=0.10,
        drawdown_mode="STATIC",
        consistency_cap=None,
        trail_lock_at_initial=False,
    )
    res_eod = _simulate_paths_vectorized(
        boot,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.10,
        daily_loss_pct=0.08,
        max_loss_pct=0.10,
        drawdown_mode="EOD_TRAILING",
        consistency_cap=None,
        trail_lock_at_initial=False,
    )
    assert res_static.p_bust == 0.0
    assert res_eod.p_bust == 1.0


def test_prop_mc_daily_limit_and_consistency_rule() -> None:
    from prereg_quant.prop_mc import _simulate_paths_vectorized

    # Consistency rule: Day 1 earns +8% (80% of 10% target). With cap=0.50, total profit must reach 16%!
    path = np.array([[4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # 2% risk -> +8%, +2% = +10%
    res_uncapped = _simulate_paths_vectorized(
        path,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.10,
        daily_loss_pct=0.03,
        max_loss_pct=0.10,
        drawdown_mode="STATIC",
        consistency_cap=None,
        trail_lock_at_initial=False,
    )
    res_capped = _simulate_paths_vectorized(
        path,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.10,
        daily_loss_pct=0.03,
        max_loss_pct=0.10,
        drawdown_mode="STATIC",
        consistency_cap=0.50,
        trail_lock_at_initial=False,
    )
    assert res_uncapped.p_pass == 1.0
    assert res_capped.p_pass == 0.0
    assert res_capped.p_consistency_blocked == 1.0

    # Daily loss limit breach: single -2R day at 2% risk = -4% < -3% daily limit -> bust
    bust_path = np.array([[-2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]])
    res_daily = _simulate_paths_vectorized(
        bust_path,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.10,
        daily_loss_pct=0.03,
        max_loss_pct=0.10,
        drawdown_mode="STATIC",
        consistency_cap=None,
        trail_lock_at_initial=False,
    )
    assert res_daily.p_bust == 1.0


def test_prop_mc_lifecycle_asymmetric_risk_percentiles_and_fee_metric() -> None:
    rng = np.random.default_rng(314)
    daily_r = rng.normal(0.08, 1.0, size=500)
    rules = PropRules(
        initial_balance=100_000.0,
        eval_risk_pct=0.02,
        funded_risk_pct=0.01,
        eval_max_loss_pct=0.10,
        funded_max_loss_pct=0.10,
        challenge_fee=500.0,
    )
    lc = simulate_prop_lifecycle(daily_r, rules, n_paths=2000, avg_block=5.0, seed=42)
    assert lc.eval_result.dd_p95_pct >= lc.eval_result.dd_p50_pct
    assert lc.eval_result.dd_p99_pct >= lc.eval_result.dd_p95_pct
    assert lc.funded_result.dd_p50_pct < lc.eval_result.dd_p50_pct
    assert lc.p_first_payout == pytest.approx(lc.p_eval_pass * lc.p_funded_given_eval)
    assert lc.fee_per_1k_max_dd_eval == pytest.approx(50.0)
    assert fee_per_1k_max_dd(500.0, 100_000.0, 0.05) == pytest.approx(100.0)


# --------------------------------------------------------------------------- anonymized dataset test


def test_deathdiag_180_anonymized_csv_exact_counts() -> None:
    csv_path = REPO_ROOT / "data" / "deathdiag_180_anonymized.csv"
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 180
    assert list(rows[0].keys()) == ["family_idx", "group", "mechanism_class", "death_kind", "net_stat_bucket"]

    grp = collections.Counter(r["group"] for r in rows)
    assert grp == {"audited_second_edge": 101, "baseline_variant": 12, "unaudited_miner": 67}

    kinds_2nd = collections.Counter(r["death_kind"] for r in rows if r["group"] == "audited_second_edge")
    assert kinds_2nd == {"a": 49, "a_prime": 13, "b": 8, "v": 16, "g": 15}

    stat_2nd = collections.Counter(r["net_stat_bucket"] for r in rows if r["group"] == "audited_second_edge")
    assert stat_2nd["<0.0"] + stat_2nd["0.0_to_1.28"] == 71
    assert stat_2nd["1.28_to_2.0"] == 15
    assert stat_2nd[">=2.0"] == 4
    assert stat_2nd["missing"] == 11


def test_ledger_reordering_and_prev_hash_tamper_detected() -> None:
    ledger = PreRegLedger()
    ledger.register_family("FAM_A", {"k": 1}, timestamp_utc="2026-01-01T00:00:00Z")  # holdout-sealed
    ledger.seal_holdout("FAM_A", "2021-01-01", "2025-12-31", "sha256:x", timestamp_utc="2026-01-01T00:01:00Z")  # holdout-sealed
    ledger.record_evaluation("FAM_A", "DISCOVERY", {"z1": 0.5}, timestamp_utc="2026-01-01T00:02:00Z")  # holdout-sealed

    entries = list(ledger.entries)
    swapped = PreRegLedger([entries[0], entries[2], entries[1]])
    ver = swapped.verify()
    assert ver.ok is False
    assert any("seq mismatch" in e or "prev_hash mismatch" in e for e in ver.errors)


def test_hansen_spa_input_validation() -> None:
    with pytest.raises(ValueError):
        hansen_spa(np.zeros((15, 3)))
    mat = np.zeros((40, 2))
    mat[0, 0] = np.nan
    with pytest.raises(ValueError):
        hansen_spa(mat)


def test_prop_mc_trail_lock_at_initial_behavior() -> None:
    from prereg_quant.prop_mc import _simulate_paths_vectorized

    # Path goes +6R (+12%), then drops -5R (-10% -> net +2%).
    # Without trail_lock_at_initial: EOD floor = +12% - 10% = +2% -> net +2% hits floor -> BUST.
    # With trail_lock_at_initial: EOD floor is capped at 0% (initial balance) -> net +2% > 0% -> SURVIVES and later hits +10%.
    path = np.array([[3.0, 3.0, -2.5, -2.5, 4.0, 4.0, 4.0, 4.0, 2.0, 0.0]])
    res_unlocked = _simulate_paths_vectorized(
        path,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.20,
        daily_loss_pct=0.08,
        max_loss_pct=0.10,
        drawdown_mode="EOD_TRAILING",
        consistency_cap=None,
        trail_lock_at_initial=False,
    )
    res_locked = _simulate_paths_vectorized(
        path,
        initial_balance=100_000.0,
        risk_pct=0.02,
        target_pct=0.20,
        daily_loss_pct=0.08,
        max_loss_pct=0.10,
        drawdown_mode="EOD_TRAILING",
        consistency_cap=None,
        trail_lock_at_initial=True,
    )
    assert res_unlocked.p_bust == 1.0
    assert res_locked.p_bust == 0.0
    assert res_locked.p_pass == 1.0


# --------------------------------------------------------------------------- linter & CLI tests


def test_package_version_and_linter_exports() -> None:
    assert __version__ == "0.3.0"
    assert set(RULE_SEVERITY) >= {
        "SHIFT1_LATENCY_RISK",
        "PNL_CLIP_TRAP",
        "EXCHANGE_CAL_MISSING_START",
        "HOLDOUT_DATE_LITERAL",
        "SECRET_LEAK",
    }
    assert callable(lint_source)
    assert callable(lint_file)
    assert callable(lint_path)


def test_linter_shift1_latency_risk_tp_and_tn() -> None:
    tp_src = (
        "pnl = signal.shift(1) * returns\n"
        "net = weight.shift().mul(ret)\n"
        "exposure *= pos.shift(periods=1)\n"
    )
    tp_findings = [f for f in lint_source(tp_src) if f.rule == "SHIFT1_LATENCY_RISK"]
    assert len(tp_findings) == 3
    assert all(f.severity == "WARNING" for f in tp_findings)

    tn_src = (
        "pnl_ok = signal.shift(1) * returns  # latency-ok\n"
        "pnl_causal = signal.shift(2) * returns\n"
        "scaled_vol = volume.shift(1) * 2.0\n"
    )
    tn_findings = [f for f in lint_source(tn_src) if f.rule == "SHIFT1_LATENCY_RISK"]
    assert tn_findings == []


def test_linter_pnl_clip_trap_tp_and_tn() -> None:
    tp_src = (
        "import numpy as np\n"
        "clean_pnl = pnl.clip(-0.05, 0.05)\n"
        "capped = np.clip(r_net, -2.0, 2.0)\n"
        "eq = df['equity'].clip(lower=0.0)\n"
        "gross = np.clip(a=r_gross, a_min=-1.0, a_max=1.0)\n"
    )
    tp_findings = [f for f in lint_source(tp_src) if f.rule == "PNL_CLIP_TRAP"]
    assert len(tp_findings) == 4
    assert all(f.severity == "ERROR" for f in tp_findings)

    tn_src = (
        "import numpy as np\n"
        "zscore = raw_signal.clip(-3.0, 3.0)\n"
        "weights = np.clip(alpha_score, -1.0, 1.0)\n"
    )
    tn_findings = [f for f in lint_source(tn_src) if f.rule == "PNL_CLIP_TRAP"]
    assert tn_findings == []


def test_linter_exchange_cal_missing_start_tp_and_tn() -> None:
    tp_chained = (
        "import exchange_calendars as xcals\n"
        "sessions = xcals.get_calendar('XNYS').sessions_in_range('2010-01-01', '2020-12-31')\n"
    )
    f_chained = [f for f in lint_source(tp_chained) if f.rule == "EXCHANGE_CAL_MISSING_START"]
    assert len(f_chained) == 1
    assert f_chained[0].severity == "ERROR"

    tp_var = (
        "from exchange_calendars import get_calendar\n"
        "cal = get_calendar('XNYS')\n"
        "sched = cal.schedule('2010-01-01', '2020-12-31')\n"
    )
    f_var = [f for f in lint_source(tp_var) if f.rule == "EXCHANGE_CAL_MISSING_START"]
    assert len(f_var) == 2

    tp_method_no_start = (
        "import exchange_calendars as xcals\n"
        "cal = xcals.get_calendar('XNYS', start='2000-01-01')\n"
        "s = cal.sessions_in_range()\n"
    )
    f_no_start = [f for f in lint_source(tp_method_no_start) if f.rule == "EXCHANGE_CAL_MISSING_START"]
    assert len(f_no_start) == 1

    tn_src = (
        "import exchange_calendars as xcals\n"
        "cal = xcals.get_calendar('XNYS', start='2000-01-01')\n"
        "sessions = cal.sessions_in_range('2010-01-01', '2020-12-31')\n"
        "sched = cal.schedule(start='2010-01-01', end='2020-12-31')\n"
    )
    assert [f for f in lint_source(tn_src) if f.rule == "EXCHANGE_CAL_MISSING_START"] == []


def test_linter_holdout_date_literal_tp_and_tn() -> None:
    tp_src = (
        "DISCOVERY_END = '2020-12-31'\n"
        "PEEK_START = '2022-01-01'\n"
        "PEEK_END = '2025-06-30'\n"
    )
    tp_findings = [f for f in lint_source(tp_src) if f.rule == "HOLDOUT_DATE_LITERAL"]
    assert len(tp_findings) == 2
    assert all(f.severity == "WARNING" for f in tp_findings)

    tn_discovery = "START = '2010-01-01'\nEND = '2020-12-31'\n"
    assert [f for f in lint_source(tn_discovery) if f.rule == "HOLDOUT_DATE_LITERAL"] == []

    tn_sealed = "HOLDOUT_START = '2021-01-01'  # holdout-sealed\n"
    assert [f for f in lint_source(tn_sealed) if f.rule == "HOLDOUT_DATE_LITERAL"] == []

    tn_confirm = "confirm_lock('abc123')\nHOLDOUT_START = '2023-03-15'\n"
    assert [f for f in lint_source(tn_confirm) if f.rule == "HOLDOUT_DATE_LITERAL"] == []

    tn_docstring = '"""Example window 2021-01-01 to 2025-12-31."""\nX = 1\n'
    assert [f for f in lint_source(tn_docstring) if f.rule == "HOLDOUT_DATE_LITERAL"] == []


def test_linter_secret_leak_tp_and_tn() -> None:
    # Assemble synthetic token patterns dynamically so this test file contains zero credential literals
    fake_api = "sk-" + "AbCdEfGh1234567890"
    fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0"
    fake_aws = "AKIA" + "0123456789ABCDEF"
    fake_tg = "123456789" + ":" + "A" * 35

    tp_src = (
        f"OPENAI = '{fake_api}'\n"
        f"GH = '{fake_gh}'\n"
        f"AWS = '{fake_aws}'\n"
        f"TG = '{fake_tg}'\n"
    )
    tp_findings = [f for f in lint_source(tp_src) if f.rule == "SECRET_LEAK"]
    assert len(tp_findings) == 4
    assert all(f.severity == "ERROR" for f in tp_findings)

    tn_src = (
        "import os\n"
        "api_key = os.environ.get('API_KEY', '')\n"
        "token_label = 'risk-adjusted-sharpe-score'\n"
    )
    assert [f for f in lint_source(tn_src) if f.rule == "SECRET_LEAK"] == []


def test_linter_syntax_error_and_directory_scan(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text("x = 1 + 2\n", encoding="utf-8", newline="\n")
    (tmp_path / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8", newline="\n")
    report = lint_path(tmp_path, strict=True)
    assert isinstance(report, LintReport)
    assert report.files_scanned == 2
    assert report.ok is False
    assert report.n_errors == 1
    assert report.findings[0].rule == "SYNTAX_ERROR"
    assert isinstance(report.findings[0], LintFinding)


def test_cli_lint_exit_codes_and_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_file = tmp_path / "clean_strat.py"
    clean_file.write_text("pnl = signal.shift(2) * returns\n", encoding="utf-8", newline="\n")

    warn_file = tmp_path / "warn_strat.py"
    warn_file.write_text("pnl = signal.shift(1) * returns\n", encoding="utf-8", newline="\n")

    err_file = tmp_path / "err_strat.py"
    err_file.write_text("clipped = pnl.clip(-0.02, 0.02)\n", encoding="utf-8", newline="\n")

    # Clean file -> exit 0 in strict mode
    rc_clean = cli_main(["lint", str(clean_file), "--strict"])
    assert rc_clean == 0
    assert "PASS" in capsys.readouterr().out

    # Warning-only file -> exit 0 normally, exit 1 under --strict
    rc_warn_loose = cli_main(["lint", str(warn_file)])
    assert rc_warn_loose == 0
    capsys.readouterr()

    rc_warn_strict = cli_main(["lint", str(warn_file), "--strict", "--json"])
    assert rc_warn_strict == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["strict"] is True
    assert payload["counts"] == {"total": 1, "errors": 0, "warnings": 1}
    assert payload["findings"][0]["rule"] == "SHIFT1_LATENCY_RISK"

    # Error file -> exit 1 even without --strict
    rc_err = cli_main(["lint", str(err_file), "--json"])
    assert rc_err == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["counts"]["errors"] == 1
    assert err_payload["findings"][0]["rule"] == "PNL_CLIP_TRAP"

    # Missing path -> exit 2
    rc_missing = cli_main(["lint", str(tmp_path / "does_not_exist.py")])
    assert rc_missing == 2
    capsys.readouterr()


def test_cli_verify_ledger_jsonl_json_and_tamper(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = PreRegLedger()
    ledger.register_family("FAM_CLI_01", {"cells": [{"k": 5}]}, timestamp_utc="2026-01-01T00:00:00Z")  # holdout-sealed
    ledger.seal_holdout(
        "FAM_CLI_01",
        "2021-01-01",
        "2025-12-31",
        "sha256:feedface",
        timestamp_utc="2026-01-01T00:01:00Z",  # holdout-sealed
    )
    ledger.record_evaluation("FAM_CLI_01", "DISCOVERY", {"spa_z1": 1.85}, timestamp_utc="2026-01-01T00:02:00Z")  # holdout-sealed

    # 1. JSONL format written by PreRegLedger.save()
    jsonl_path = ledger.save(tmp_path / "ledger.jsonl")
    rc_ok = cli_main(["verify-ledger", str(jsonl_path)])
    assert rc_ok == 0
    assert "OK: verified 3 ledger entries" in capsys.readouterr().out

    # 2. Standard JSON array format (.json) with --json output
    json_path = tmp_path / "ledger.json"
    json_path.write_text(
        json.dumps([e.to_dict() for e in ledger.entries], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    rc_json = cli_main(["verify-ledger", str(json_path), "--json"])
    assert rc_json == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["ok"] is True
    assert ver_payload["n_entries"] == 3
    assert ver_payload["head_hash"] == ledger.head_hash
    assert ver_payload["errors"] == []

    # 3. Tampered ledger -> exit 1
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(
        json_path.read_text(encoding="utf-8").replace("1.85", "4.20"),
        encoding="utf-8",
        newline="\n",
    )
    rc_bad = cli_main(["verify-ledger", str(tampered_path), "--json"])
    assert rc_bad == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["ok"] is False
    assert any("tamper" in err for err in bad_payload["errors"])


def test_cli_verify_ledger_missing_and_malformed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_missing = cli_main(["verify-ledger", str(tmp_path / "missing.json")])
    assert rc_missing == 2
    capsys.readouterr()

    malformed = tmp_path / "bad.json"
    malformed.write_text("{not valid json\n", encoding="utf-8", newline="\n")
    rc_malformed = cli_main(["verify-ledger", str(malformed)])
    assert rc_malformed == 1
    capsys.readouterr()


# --------------------------------------------------------------------------- OpenTimestamps (ots) tests


def test_ots_compute_head_digest_and_offline_stamping(tmp_path: Path) -> None:
    ledger = PreRegLedger()
    ledger.register_family("FAM_OTS_01", {"cells": [{"k": 10}]}, timestamp_utc="2026-01-01T00:00:00Z")  # holdout-sealed
    ledger.seal_holdout(
        "FAM_OTS_01",
        "2021-01-01",
        "2025-12-31",
        "sha256:cafebabe",
        timestamp_utc="2026-01-01T00:01:00Z",  # holdout-sealed
    )
    jsonl_path = ledger.save(tmp_path / "ots_ledger.jsonl")
    json_path = tmp_path / "ots_ledger.json"
    json_path.write_text(
        json.dumps({"entries": [e.to_dict() for e in ledger.entries]}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    assert compute_ledger_head_digest(ledger) == ledger.head_hash
    assert compute_ledger_head_digest(jsonl_path) == ledger.head_hash
    assert compute_ledger_head_digest(str(json_path)) == ledger.head_hash
    assert compute_ledger_head_digest(b"raw-bytes") == sha256_hex(b"raw-bytes")

    with pytest.raises(TypeError):
        compute_ledger_head_digest(12345)  # type: ignore[arg-type]

    # Offline injectable fetcher: first calendar fails, second succeeds
    calls: list[tuple[str, bytes, float]] = []

    def fake_fetcher(url: str, digest_bytes: bytes, timeout_s: float) -> bytes:
        calls.append((url, digest_bytes, timeout_s))
        if len(calls) == 1:
            raise OSError("simulated timeout on primary calendar")
        return b"\x00OTS_MOCK_PROOF\x01" + digest_bytes[:4]

    stamp = stamp_digest_opentimestamps(
        ledger.head_hash,
        calendars=DEFAULT_OTS_CALENDARS,
        timeout_s=3.5,
        fetcher=fake_fetcher,
    )
    assert isinstance(stamp, LedgerStamp)
    assert len(calls) == 2
    assert calls[1][1] == bytes.fromhex(ledger.head_hash)
    assert stamp.digest_hex == ledger.head_hash
    assert stamp.calendar_url == DEFAULT_OTS_CALENDARS[1]
    assert stamp.status == "pending_bitcoin_confirmation"

    receipt_path = save_stamp_receipt(stamp, tmp_path / "receipt.json")
    assert b"\r\n" not in receipt_path.read_bytes()
    reloaded = load_stamp_receipt(receipt_path)
    assert reloaded == stamp

    ok_ledger, msg_ledger = verify_stamp_binding(ledger, receipt_path)
    assert ok_ledger is True
    assert "OK:" in msg_ledger

    ok_path, _ = verify_stamp_binding(jsonl_path, receipt_path)
    assert ok_path is True

    # Invalid digest rejected
    with pytest.raises(ValueError):
        stamp_digest_opentimestamps("not-a-sha256", fetcher=fake_fetcher)

    # All calendars failing raises RuntimeError
    def always_fail(url: str, digest_bytes: bytes, timeout_s: float) -> bytes:
        raise OSError("offline")

    with pytest.raises(RuntimeError):
        stamp_digest_opentimestamps(ledger.head_hash, fetcher=always_fail)


def test_ots_verify_stamp_binding_detects_tamper_mismatch_and_bad_proof(tmp_path: Path) -> None:
    ledger = PreRegLedger()
    ledger.register_family("FAM_OTS_02", {"cells": [{"k": 3}]}, timestamp_utc="2026-01-01T00:00:00Z")  # holdout-sealed
    ledger.record_evaluation("FAM_OTS_02", "DISCOVERY", {"spa_z1": 1.25}, timestamp_utc="2026-01-01T00:01:00Z")  # holdout-sealed
    ledger_path = ledger.save(tmp_path / "ledger.jsonl")

    stamp = stamp_digest_opentimestamps(
        ledger.head_hash,
        fetcher=lambda u, d, t: b"MOCK_OTS_PROOF",
    )
    receipt_path = save_stamp_receipt(stamp, tmp_path / "receipt.json")

    # 1. Tampered ledger content -> fails ledger integrity check
    tampered_path = tmp_path / "tampered.jsonl"
    tampered_path.write_text(
        ledger_path.read_text(encoding="utf-8").replace("1.25", "4.50"),
        encoding="utf-8",
        newline="\n",
    )
    ok_tamp, msg_tamp = verify_stamp_binding(tampered_path, receipt_path)
    assert ok_tamp is False
    assert "integrity" in msg_tamp.lower()

    # 2. Valid ledger with additional entry -> head digest mismatch
    ledger.record_evaluation("FAM_OTS_02", "DISCOVERY", {"spa_z1": 1.30}, timestamp_utc="2026-01-01T00:02:00Z")  # holdout-sealed
    ok_mis, msg_mis = verify_stamp_binding(ledger, receipt_path)
    assert ok_mis is False
    assert "mismatch" in msg_mis.lower()

    # 3. Raw bytes binding works when digest matches, fails when modified
    raw_blob = b"pre-registered-dataset-snapshot"
    blob_stamp = stamp_digest_opentimestamps(
        compute_ledger_head_digest(raw_blob),
        fetcher=lambda u, d, t: b"PROOF_BLOB",
    )
    blob_receipt = save_stamp_receipt(blob_stamp, tmp_path / "blob_receipt.json")
    assert verify_stamp_binding(raw_blob, blob_receipt)[0] is True
    assert verify_stamp_binding(b"mutated-snapshot", blob_receipt)[0] is False

    # 4. Empty or invalid base64 proof rejected
    bad_proof = tmp_path / "bad_proof.json"
    bad_data = stamp.to_dict()
    bad_data["ots_bytes_b64"] = ""
    bad_proof.write_text(json.dumps(bad_data) + "\n", encoding="utf-8", newline="\n")
    ok_empty, msg_empty = verify_stamp_binding(ledger_path, bad_proof)
    assert ok_empty is False
    assert "proof" in msg_empty.lower()


def test_cli_stamp_and_verify_stamp_offline_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = PreRegLedger()
    ledger.register_family("FAM_CLI_OTS", {"cells": [{"k": 7}]}, timestamp_utc="2026-01-01T00:00:00Z")  # holdout-sealed
    ledger_path = ledger.save(tmp_path / "ledger.jsonl")
    receipt_path = tmp_path / "ledger.ots.json"

    rc_stamp = cli_main(["stamp", str(ledger_path), "--out", str(receipt_path), "--offline-dry-run", "--json"])
    assert rc_stamp == 0
    stamp_out = json.loads(capsys.readouterr().out)
    assert stamp_out["ok"] is True
    assert stamp_out["receipt"]["digest_hex"] == ledger.head_hash
    assert stamp_out["receipt"]["status"] == "offline_dry_run"
    assert receipt_path.exists()

    rc_ver = cli_main(["verify-stamp", str(ledger_path), str(receipt_path), "--json"])
    assert rc_ver == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["ok"] is True

    # Tampered ledger fails both stamp and verify-stamp
    tampered_path = tmp_path / "tampered.jsonl"
    tampered_path.write_text(
        ledger_path.read_text(encoding="utf-8").replace("FAM_CLI_OTS", "FAM_EVIL_00"),
        encoding="utf-8",
        newline="\n",
    )
    assert cli_main(["stamp", str(tampered_path), "--offline-dry-run"]) == 1
    capsys.readouterr()

    assert cli_main(["verify-stamp", str(tampered_path), str(receipt_path)]) == 1
    capsys.readouterr()

    assert cli_main(["stamp", str(tmp_path / "missing.jsonl"), "--offline-dry-run"]) == 2
    capsys.readouterr()
    assert cli_main(["verify-stamp", str(ledger_path), str(tmp_path / "missing.ots.json")]) == 2
    capsys.readouterr()


# --------------------------------------------------------------------------- 180-family death_map tests


def test_death_map_exact_180_family_counts_and_null_benchmark() -> None:
    records = load_death_archive()
    assert len(records) == 180

    summary = summarize_death_map(records)
    assert summary["total"] == 180
    assert summary["by_group"]["audited_second_edge"]["count"] == 101
    assert summary["by_group"]["baseline_variant"]["count"] == 12
    assert summary["by_group"]["unaudited_miner"]["count"] == 67

    aud = summary["audited_second_edge"]
    assert aud["n"] == 101
    assert aud["death_kinds"] == {"a": 49, "a_prime": 13, "b": 8, "v": 16, "g": 15}
    assert aud["zero_edge_count"] == 62
    assert aud["zero_edge_share"] == pytest.approx(62 / 101)

    nb = summary["null_benchmark"]
    assert nb["n_measured"] == 90
    assert nb["n_missing"] == 11
    assert nb["observed_lt_128"] == 71
    assert nb["observed_128_to_20"] == 15
    assert nb["observed_ge_2"] == 4
    assert nb["expected_ge_2_null"] == pytest.approx(90 * 0.02275013194817921, abs=1e-4)
    assert nb["expected_128_to_20_null"] == pytest.approx(90 * 0.07752233642530574, abs=1e-4)
    assert nb["binom_p_ge_2_greater"] == pytest.approx(0.1489, abs=1e-3)
    assert nb["binom_p_ge_2_greater"] > 0.05

    ranking = summary["mechanism_ranking"]
    assert len(ranking) == len(summary["by_mechanism_class"])
    counts_seq = [row["count"] for row in ranking]
    assert counts_seq == sorted(counts_seq, reverse=True)
    assert sum(counts_seq) == 180
    assert ranking[0]["count"] == 13

    md = format_death_map_markdown(summary)
    assert "180 Strategy Families" in md
    assert "Audited Second-Edge Breakdown (n = 101)" in md
    assert "62/101" in md
    assert "Mechanism Class Death-Cause Ranking" in md


def test_death_map_schema_validation_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("family_idx,group\nFAM_1,audited_second_edge\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="missing required column"):
        load_death_archive(bad_csv)

    # Default bundled CSV in Markdown mode
    rc_md = cli_main(["death-map"])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "180 Strategy Families" in md_out
    assert "| `a` |" in md_out

    # Explicit CSV path in --json mode
    csv_path = REPO_ROOT / "data" / "deathdiag_180_anonymized.csv"
    rc_json = cli_main(["death-map", str(csv_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 180
    assert payload["audited_second_edge"]["death_kinds"] == {
        "a": 49,
        "a_prime": 13,
        "b": 8,
        "v": 16,
        "g": 15,
    }

    # Missing CSV -> exit 2
    rc_missing = cli_main(["death-map", str(tmp_path / "missing.csv")])
    assert rc_missing == 2
    capsys.readouterr()
