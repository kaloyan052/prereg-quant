"""Block-bootstrap Prop-Firm Evaluation & Funded-to-First-Payout Monte Carlo simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from prereg_quant.gates import stationary_bootstrap_indices

DrawdownMode = Literal["STATIC", "EOD_TRAILING"]


@dataclass(frozen=True)
class PropRules:
    """Contract rules and risk sizing for a two-stage prop-firm account."""

    initial_balance: float = 100_000.0
    eval_target_pct: float = 0.10
    eval_daily_loss_pct: float = 0.03
    eval_max_loss_pct: float = 0.10
    eval_drawdown_mode: DrawdownMode = "EOD_TRAILING"
    eval_risk_pct: float = 0.02
    eval_horizon_days: int = 60
    funded_target_pct: float = 0.05
    funded_daily_loss_pct: float = 0.03
    funded_max_loss_pct: float = 0.10
    funded_drawdown_mode: DrawdownMode = "EOD_TRAILING"
    funded_risk_pct: float = 0.01
    funded_horizon_days: int = 120
    consistency_cap: float | None = 0.50
    trail_lock_at_initial: bool = False
    challenge_fee: float = 500.0
    payout_split: float = 0.80


@dataclass(frozen=True)
class StageResult:
    """Outcome summary for a single prop-firm stage (Evaluation or Funded-to-Payout)."""

    n_paths: int
    p_pass: float
    p_bust: float
    p_timeout: float
    p_consistency_blocked: float
    dd_p50_pct: float
    dd_p95_pct: float
    dd_p99_pct: float
    dd_p50_usd: float
    dd_p95_usd: float
    median_days_to_pass: float
    path_max_dd_pct: np.ndarray


@dataclass(frozen=True)
class LifecycleResult:
    """Combined Evaluation -> Funded-to-First-Payout simulation summary."""

    eval_result: StageResult
    funded_result: StageResult
    p_eval_pass: float
    p_funded_given_eval: float
    p_first_payout: float
    expected_gross_payout_usd: float
    expected_net_ev_usd: float
    fee_per_1k_max_dd_eval: float
    fee_per_1k_max_dd_funded: float


def fee_per_1k_max_dd(challenge_fee: float, initial_balance: float, max_loss_pct: float) -> float:
    """Compute true challenge cost per $1,000 of permitted maximum drawdown capital."""
    if challenge_fee < 0.0:
        raise ValueError("challenge_fee must be >= 0")
    max_dd_usd = float(initial_balance) * float(max_loss_pct)
    if max_dd_usd <= 0.0:
        raise ValueError("initial_balance * max_loss_pct must be > 0")
    return float(challenge_fee / (max_dd_usd / 1000.0))


def _simulate_paths_vectorized(
    boot_daily_r: np.ndarray,
    *,
    initial_balance: float,
    risk_pct: float,
    target_pct: float,
    daily_loss_pct: float,
    max_loss_pct: float,
    drawdown_mode: DrawdownMode,
    consistency_cap: float | None,
    trail_lock_at_initial: bool,
) -> StageResult:
    """Simulate prop-firm paths day-by-day across pre-sampled daily R-multiples."""
    n_paths, horizon = boot_daily_r.shape
    if drawdown_mode not in ("STATIC", "EOD_TRAILING"):
        raise ValueError(f"Unsupported drawdown_mode: {drawdown_mode!r}")
    if consistency_cap is not None and not (0.0 < consistency_cap <= 1.0):
        raise ValueError("consistency_cap must be in (0, 1] or None")

    daily_pnl_pct = boot_daily_r * float(risk_pct)
    cum_pnl_pct = np.cumsum(daily_pnl_pct, axis=1)

    # Track worst drawdown per path up to termination (or horizon end)
    peak_cum_pct = np.maximum.accumulate(np.maximum(cum_pnl_pct, 0.0), axis=1)
    if drawdown_mode == "STATIC":
        floor_pct = np.full_like(cum_pnl_pct, -float(max_loss_pct))
    else:
        floor_pct = peak_cum_pct - float(max_loss_pct)
        if trail_lock_at_initial:
            floor_pct = np.minimum(floor_pct, 0.0)

    bust_mat = (daily_pnl_pct <= -float(daily_loss_pct)) | (cum_pnl_pct <= floor_pct)

    if consistency_cap is None:
        pass_mat = cum_pnl_pct >= float(target_pct)
        cons_blocked_mat = np.zeros_like(pass_mat, dtype=bool)
    else:
        best_day_pct = np.maximum.accumulate(np.maximum(daily_pnl_pct, 0.0), axis=1)
        required_profit_pct = np.maximum(float(target_pct), best_day_pct / float(consistency_cap))
        pass_mat = cum_pnl_pct >= required_profit_pct
        cons_blocked_mat = (cum_pnl_pct >= float(target_pct)) & (~pass_mat)

    first_bust = np.where(bust_mat.any(axis=1), bust_mat.argmax(axis=1), horizon)
    first_pass = np.where(pass_mat.any(axis=1), pass_mat.argmax(axis=1), horizon)

    passed = first_pass < first_bust
    busted = first_bust < first_pass
    timeout = ~(passed | busted)

    # Path termination index (inclusive) for realistic drawdown measurement while account is active
    end_idx = np.minimum(np.minimum(first_pass, first_bust), horizon - 1)
    cons_blocked_at_end = timeout & cons_blocked_mat[np.arange(n_paths), end_idx]

    # Compute exact path drawdown (from running peak incl. start=0) up to end_idx
    dd_series = peak_cum_pct - cum_pnl_pct
    path_max_dd_pct = np.empty(n_paths, dtype=float)
    for i in range(n_paths):
        path_max_dd_pct[i] = float(dd_series[i, : end_idx[i] + 1].max())

    dd_p50 = float(np.percentile(path_max_dd_pct, 50))
    dd_p95 = float(np.percentile(path_max_dd_pct, 95))
    dd_p99 = float(np.percentile(path_max_dd_pct, 99))

    pass_days = (first_pass[passed] + 1).astype(float)
    med_days = float(np.median(pass_days)) if pass_days.size else float("nan")

    return StageResult(
        n_paths=n_paths,
        p_pass=float(passed.mean()),
        p_bust=float(busted.mean()),
        p_timeout=float(timeout.mean()),
        p_consistency_blocked=float(cons_blocked_at_end.mean()),
        dd_p50_pct=dd_p50,
        dd_p95_pct=dd_p95,
        dd_p99_pct=dd_p99,
        dd_p50_usd=dd_p50 * float(initial_balance),
        dd_p95_usd=dd_p95 * float(initial_balance),
        median_days_to_pass=med_days,
        path_max_dd_pct=path_max_dd_pct,
    )


def simulate_stage(
    daily_r: np.ndarray,
    *,
    initial_balance: float = 100_000.0,
    risk_pct: float = 0.02,
    target_pct: float = 0.10,
    daily_loss_pct: float = 0.03,
    max_loss_pct: float = 0.10,
    drawdown_mode: DrawdownMode = "EOD_TRAILING",
    horizon_days: int = 60,
    consistency_cap: float | None = 0.50,
    trail_lock_at_initial: bool = False,
    n_paths: int = 10_000,
    avg_block: float = 5.0,
    seed: int | None = 42,
) -> StageResult:
    """Run stationary block-bootstrap Monte Carlo for a single prop-firm stage."""
    r = np.asarray(daily_r, dtype=float)
    if r.ndim != 1 or r.size < 10:
        raise ValueError("daily_r must be a 1D array with at least 10 daily observations")
    if not np.isfinite(r).all():
        raise ValueError("daily_r must contain only finite numbers")

    idx = stationary_bootstrap_indices(r.size, n_paths, avg_block=avg_block, seed=seed, length=horizon_days)
    boot_r = r[idx]
    return _simulate_paths_vectorized(
        boot_r,
        initial_balance=initial_balance,
        risk_pct=risk_pct,
        target_pct=target_pct,
        daily_loss_pct=daily_loss_pct,
        max_loss_pct=max_loss_pct,
        drawdown_mode=drawdown_mode,
        consistency_cap=consistency_cap,
        trail_lock_at_initial=trail_lock_at_initial,
    )


def simulate_prop_lifecycle(
    daily_r: np.ndarray,
    rules: PropRules | None = None,
    *,
    n_paths: int = 10_000,
    avg_block: float = 5.0,
    seed: int = 42,
) -> LifecycleResult:
    """Simulate full Evaluation -> Funded-to-First-Payout lifecycle with asymmetric risk sizing."""
    cfg = rules or PropRules()
    eval_res = simulate_stage(
        daily_r,
        initial_balance=cfg.initial_balance,
        risk_pct=cfg.eval_risk_pct,
        target_pct=cfg.eval_target_pct,
        daily_loss_pct=cfg.eval_daily_loss_pct,
        max_loss_pct=cfg.eval_max_loss_pct,
        drawdown_mode=cfg.eval_drawdown_mode,
        horizon_days=cfg.eval_horizon_days,
        consistency_cap=cfg.consistency_cap,
        trail_lock_at_initial=cfg.trail_lock_at_initial,
        n_paths=n_paths,
        avg_block=avg_block,
        seed=seed,
    )
    funded_res = simulate_stage(
        daily_r,
        initial_balance=cfg.initial_balance,
        risk_pct=cfg.funded_risk_pct,
        target_pct=cfg.funded_target_pct,
        daily_loss_pct=cfg.funded_daily_loss_pct,
        max_loss_pct=cfg.funded_max_loss_pct,
        drawdown_mode=cfg.funded_drawdown_mode,
        horizon_days=cfg.funded_horizon_days,
        consistency_cap=cfg.consistency_cap,
        trail_lock_at_initial=cfg.trail_lock_at_initial,
        n_paths=n_paths,
        avg_block=avg_block,
        seed=seed + 10_001,
    )

    p_eval = eval_res.p_pass
    p_funded = funded_res.p_pass
    p_first_payout = p_eval * p_funded
    gross_payout = cfg.initial_balance * cfg.funded_target_pct * cfg.payout_split
    expected_net_ev = p_first_payout * gross_payout - cfg.challenge_fee

    return LifecycleResult(
        eval_result=eval_res,
        funded_result=funded_res,
        p_eval_pass=p_eval,
        p_funded_given_eval=p_funded,
        p_first_payout=p_first_payout,
        expected_gross_payout_usd=float(gross_payout),
        expected_net_ev_usd=float(expected_net_ev),
        fee_per_1k_max_dd_eval=fee_per_1k_max_dd(cfg.challenge_fee, cfg.initial_balance, cfg.eval_max_loss_pct),
        fee_per_1k_max_dd_funded=fee_per_1k_max_dd(cfg.challenge_fee, cfg.initial_balance, cfg.funded_max_loss_pct),
    )


def naive_backtest_max_dd_pct(daily_r: np.ndarray, risk_pct: float) -> float:
    """Compute naive single-path historical maximum drawdown as a fraction of initial balance."""
    r = np.asarray(daily_r, dtype=float)
    cum = np.cumsum(r * float(risk_pct))
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = peak - cum
    return float(max(0.0, dd.max()))
