"""Anti-leakage statistical and execution-causality gates for quantitative strategies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SPAResult:
    """Hansen (2005) Superior Predictive Ability test output."""

    n_periods: int
    n_models: int
    n_reps: int
    avg_block: float
    t_spa: float
    recenter_threshold: float
    p_lower: float
    p_consistent: float
    p_upper: float
    z1: float
    best_idx: int
    best_t: float
    cell_t_stats: np.ndarray


@dataclass(frozen=True)
class ClockAuditResult:
    """Cross-correlation clock-alignment scan result."""

    passed: bool
    peak_lag: int
    rho_zero: float
    rho_peak: float
    margin: float
    lag_correlations: dict[int, float]


@dataclass(frozen=True)
class FillShiftResult:
    """+1-bar fill-shift sensitivity check result."""

    passed: bool
    mean_base: float
    mean_shifted: float
    t_base: float
    t_shifted: float
    mean_retention: float
    t_drop_ratio: float


@dataclass(frozen=True)
class CausalLatencyResult:
    """Causal latency verification (shift(1) vs shift(2)) result."""

    passed: bool
    mean_lag0: float
    mean_lag1: float
    mean_lag2: float
    t_lag0: float
    t_lag1: float
    t_lag2: float
    latency_fragile: bool
    lookahead_detected: bool


@dataclass(frozen=True)
class DecompositionResult:
    """Static mean exposure vs zero-mean dynamic timing return decomposition."""

    passed: bool
    total_sharpe: float
    static_sharpe: float
    dynamic_sharpe: float
    total_t: float
    static_t: float
    dynamic_t: float
    static_pnl_share: float
    dynamic_pnl_share: float
    static_dominated: bool


def _t_stat(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return 0.0
    sd = float(a.std(ddof=1))
    if sd <= 0.0:
        return 0.0
    return float(a.mean() / sd * math.sqrt(a.size))


def _annualized_sharpe(x: np.ndarray, periods_per_year: float) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return 0.0
    sd = float(a.std(ddof=1))
    if sd <= 0.0:
        return 0.0
    return float(a.mean() / sd * math.sqrt(periods_per_year))


def stationary_bootstrap_indices(
    n: int,
    n_reps: int,
    avg_block: float = 10.0,
    seed: int | None = None,
    length: int | None = None,
) -> np.ndarray:
    """Generate Politis & Romano (1994) stationary block-bootstrap index matrix (n_reps x L)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n_reps < 1:
        raise ValueError("n_reps must be >= 1")
    rng = np.random.default_rng(seed)
    L = n if length is None else int(length)
    if L < 1:
        raise ValueError("length must be >= 1")
    p = 1.0 / max(float(avg_block), 1.0)
    idx = np.empty((n_reps, L), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_reps)
    if L > 1:
        new_block = rng.random((n_reps, L)) < p
        starts = rng.integers(0, n, (n_reps, L))
        for t in range(1, L):
            idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def hansen_spa(
    excess_returns: np.ndarray,
    *,
    n_reps: int = 2000,
    avg_block: float = 10.0,
    seed: int = 7,
    chunk: int = 512,
) -> SPAResult:
    """Compute Hansen (2005) SPA p-values (lower, consistent, upper) and normal z1 score.

    Parameters
    ----------
    excess_returns : array-like of shape (T,) or (T, K)
        Per-period excess returns (net of costs, 0 for flat periods).
    n_reps : int
        Stationary block-bootstrap replications.
    avg_block : float
        Expected geometric block length (Politis & Romano, 1994).
    seed : int
        PRNG seed for reproducibility.
    chunk : int
        Column chunk size to bound peak memory on wide model grids.
    """
    d = np.asarray(excess_returns, dtype=float)
    if d.ndim == 1:
        d = d[:, None]
    if d.ndim != 2:
        raise ValueError("excess_returns must be 1D or 2D")
    T, K = d.shape
    if T < 30:
        raise ValueError("Hansen SPA requires at least 30 periods")
    if K < 1:
        raise ValueError("Hansen SPA requires at least 1 model column")
    if not np.isfinite(d).all():
        raise ValueError("excess_returns contains NaN or Inf; fill flat periods with 0.0")

    idx = stationary_bootstrap_indices(T, n_reps, avg_block=avg_block, seed=seed)
    weights = np.bincount((idx + (np.arange(n_reps) * T)[:, None]).ravel(), minlength=n_reps * T).reshape(
        n_reps, T
    ) / float(T)

    sq_t = math.sqrt(T)
    dbar = d.mean(axis=0)
    omega = np.empty(K, dtype=float)
    for start in range(0, K, chunk):
        end = min(start + chunk, K)
        boot_means = weights @ d[:, start:end]
        omega[start:end] = sq_t * boot_means.std(axis=0, ddof=1)

    valid = omega > 0.0
    tstat = np.full(K, -np.inf, dtype=float)
    tstat[valid] = sq_t * dbar[valid] / omega[valid]

    thr = -math.sqrt(2.0 * math.log(math.log(T)))
    g_c = np.where(tstat >= thr, dbar, 0.0)
    g_l = np.maximum(dbar, 0.0)
    t_spa = max(float(tstat[valid].max()) if valid.any() else 0.0, 0.0)

    max_l = np.full(n_reps, -np.inf, dtype=float)
    max_c = np.full(n_reps, -np.inf, dtype=float)
    max_u = np.full(n_reps, -np.inf, dtype=float)

    for start in range(0, K, chunk):
        cols = np.arange(start, min(start + chunk, K))
        cols = cols[valid[cols]]
        if cols.size == 0:
            continue
        ds = weights @ d[:, cols]
        om = omega[cols]
        max_u = np.maximum(max_u, (sq_t * (ds - dbar[cols]) / om).max(axis=1))
        max_c = np.maximum(max_c, (sq_t * (ds - g_c[cols]) / om).max(axis=1))
        max_l = np.maximum(max_l, (sq_t * (ds - g_l[cols]) / om).max(axis=1))

    def _p_val(mx: np.ndarray) -> float:
        return float((np.maximum(mx, 0.0) >= t_spa).mean())

    p_l = _p_val(max_l)
    p_c = _p_val(max_c)
    p_u = _p_val(max_u)

    # Map p_consistent to finite normal z1 score (with Jeffreys-like continuity floor 0.5/(B+1))
    p_eps = 0.5 / float(n_reps + 1)
    p_clipped = min(max(p_c, p_eps), 1.0 - p_eps)
    z1 = float(stats.norm.isf(p_clipped))
    best_idx = int(np.argmax(tstat)) if valid.any() else 0
    best_t = float(tstat[best_idx]) if valid.any() else 0.0

    return SPAResult(
        n_periods=T,
        n_models=K,
        n_reps=n_reps,
        avg_block=float(avg_block),
        t_spa=t_spa,
        recenter_threshold=thr,
        p_lower=p_l,
        p_consistent=p_c,
        p_upper=p_u,
        z1=z1,
        best_idx=best_idx,
        best_t=best_t,
        cell_t_stats=tstat,
    )


def harvey_liu_threshold(
    n_trials: int,
    alpha: float = 0.05,
    *,
    two_sided: bool = True,
    method: str = "bonferroni",
) -> float:
    """Compute multiple-testing adjusted t-statistic threshold (Harvey, Liu & Zhu, 2016).

    Parameters
    ----------
    n_trials : int
        Effective number of tested strategies / cells (M >= 1).
    alpha : float
        Family-wise error rate or false discovery level in (0, 1).
    two_sided : bool
        If True, split alpha across both tails.
    method : {'bonferroni', 'sidak', 'bhy'}
        Multiple-testing correction family:
        - 'bonferroni': p_crit = alpha / M
        - 'sidak': p_crit = 1 - (1 - alpha)**(1/M)
        - 'bhy': Benjamini-Hochberg-Yekutieli FDR under arbitrary dependence,
                 p_crit = alpha / (M * sum_{i=1..M} 1/i)
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    m = float(n_trials)
    kind = method.lower()
    if kind == "bonferroni":
        p_adj = alpha / m
    elif kind == "sidak":
        p_adj = 1.0 - (1.0 - alpha) ** (1.0 / m)
    elif kind == "bhy":
        harmonic = float(np.sum(1.0 / np.arange(1, n_trials + 1, dtype=float)))
        p_adj = alpha / (m * harmonic)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    tail_p = p_adj / 2.0 if two_sided else p_adj
    tail_p = min(max(tail_p, 1e-15), 1.0 - 1e-15)
    return float(stats.norm.isf(tail_p))


def _lagged_corr(x: np.ndarray, y: np.ndarray, lag: int) -> float:
    """Correlation of x[t] with y[t - lag] on overlapping finite elements."""
    if lag > 0:
        xs = x[lag:]
        ys = y[:-lag]
    elif lag < 0:
        k = -lag
        xs = x[:-k]
        ys = y[k:]
    else:
        xs = x
        ys = y
    mask = np.isfinite(xs) & np.isfinite(ys)
    if mask.sum() < 10:
        return float("nan")
    xs = xs[mask]
    ys = ys[mask]
    sx = xs.std()
    sy = ys.std()
    if sx <= 0.0 or sy <= 0.0:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def clock_alignment_scan(
    cfd_ret: np.ndarray,
    ref_ret: np.ndarray,
    *,
    max_lag: int = 10,
    extra_lags: Sequence[int] = (-60, 60),
    min_corr_margin: float = 0.10,
) -> ClockAuditResult:
    """Scan cross-correlations over local lags and DST offsets (-60/+60 bars) to detect clock shifts."""
    c = np.asarray(cfd_ret, dtype=float)
    r = np.asarray(ref_ret, dtype=float)
    if c.shape != r.shape or c.ndim != 1:
        raise ValueError("cfd_ret and ref_ret must be 1D arrays of equal length")
    lags = sorted(set(range(-max_lag, max_lag + 1)) | set(int(k) for k in extra_lags))
    corrs: dict[int, float] = {}
    for k in lags:
        if abs(k) < c.size - 10:
            val = _lagged_corr(c, r, k)
            if math.isfinite(val):
                corrs[k] = val
    if 0 not in corrs:
        raise ValueError("Insufficient overlapping observations at lag 0")
    rho_zero = corrs[0]
    other_corrs = [v for k, v in corrs.items() if k != 0]
    best_other = max(other_corrs) if other_corrs else -1.0
    peak_lag = max(corrs, key=lambda k: corrs[k])
    rho_peak = corrs[peak_lag]
    margin = rho_zero - best_other
    passed = bool(peak_lag == 0 and margin >= min_corr_margin)
    return ClockAuditResult(
        passed=passed,
        peak_lag=peak_lag,
        rho_zero=rho_zero,
        rho_peak=rho_peak,
        margin=margin,
        lag_correlations=corrs,
    )


def fill_shift_sensitivity(
    base_returns: np.ndarray,
    shifted_returns: np.ndarray,
    *,
    max_drop_ratio: float = 0.35,
    min_retention: float = 0.50,
) -> FillShiftResult:
    """Compare baseline trade returns against +1-bar delayed entry fills to catch look-ahead or open spikes."""
    b = np.asarray(base_returns, dtype=float)
    s = np.asarray(shifted_returns, dtype=float)
    b = b[np.isfinite(b)]
    s = s[np.isfinite(s)]
    if b.size < 2 or s.size < 2:
        raise ValueError("Need at least 2 finite returns in both base_returns and shifted_returns")

    mean_b = float(b.mean())
    mean_s = float(s.mean())
    t_b = _t_stat(b)
    t_s = _t_stat(s)
    retention = (mean_s / mean_b) if mean_b > 0.0 else (1.0 if mean_s >= mean_b else 0.0)
    t_drop = ((t_b - t_s) / t_b) if t_b > 0.0 else 0.0

    passed = True
    if mean_b > 0.0:
        if mean_s <= 0.0 or retention < min_retention or t_drop > max_drop_ratio:
            passed = False
    return FillShiftResult(
        passed=passed,
        mean_base=mean_b,
        mean_shifted=mean_s,
        t_base=t_b,
        t_shifted=t_s,
        mean_retention=float(retention),
        t_drop_ratio=float(t_drop),
    )


def causal_latency_check(
    signals: np.ndarray,
    returns: np.ndarray,
    *,
    min_lag: int = 2,
    min_lag2_retention: float = 0.50,
    min_lag2_t: float = 1.28,
) -> CausalLatencyResult:
    """Enforce causal execution latency on close-to-close bar returns (shift(1) vs shift(2) guard).

    On close-to-close returns r[t] = close[t]/close[t-1] - 1:
    - lag=0: signals[t]   * r[t] -> direct look-ahead leak
    - lag=1: signals[t-1] * r[t] -> zero-latency execution (assumes instant fill at bar t-1 close)
    - lag=2: signals[t-2] * r[t] -> realistic +1-bar delayed execution after signal bar closes
    """
    sig = np.asarray(signals, dtype=float)
    ret = np.asarray(returns, dtype=float)
    if sig.shape != ret.shape or sig.ndim != 1:
        raise ValueError("signals and returns must be 1D arrays of equal length")
    if sig.size < 30:
        raise ValueError("causal_latency_check requires at least 30 bars")
    if min_lag < 1:
        raise ValueError("min_lag must be >= 1")

    pnl0 = sig * ret
    pnl1 = sig[:-1] * ret[1:]
    pnl2 = sig[:-2] * ret[2:]

    m0, m1, m2 = float(pnl0.mean()), float(pnl1.mean()), float(pnl2.mean())
    t0, t1, t2 = _t_stat(pnl0), _t_stat(pnl1), _t_stat(pnl2)

    lookahead = bool(t0 > max(abs(t2) * 1.5, 2.0) and m0 > max(m2 * 1.5, 0.0) and t2 < min_lag2_t)
    # Latency fragility: shift(1) looks strong, but realistic +1-bar execution shift(2) collapses
    fragile = False
    if min_lag >= 2 and t1 >= 1.5 and m1 > 0.0:
        ret_ratio = m2 / m1
        if m2 <= 0.0 or t2 < min_lag2_t or ret_ratio < min_lag2_retention:
            fragile = True

    passed = not lookahead and not fragile
    return CausalLatencyResult(
        passed=passed,
        mean_lag0=m0,
        mean_lag1=m1,
        mean_lag2=m2,
        t_lag0=t0,
        t_lag1=t1,
        t_lag2=t2,
        latency_fragile=fragile,
        lookahead_detected=lookahead,
    )


def static_vs_dynamic_decomposition(
    weights: np.ndarray,
    returns: np.ndarray,
    *,
    periods_per_year: float = 252.0,
    max_static_share: float = 0.50,
    min_dynamic_t: float = 1.50,
) -> DecompositionResult:
    """Decompose strategy PnL into static mean allocation (w_bar) vs demeaned dynamic timing (w(t) - w_bar)."""
    w = np.asarray(weights, dtype=float)
    r = np.asarray(returns, dtype=float)
    if w.shape != r.shape:
        raise ValueError("weights and returns must have identical shape")
    if w.ndim == 1:
        w = w[:, None]
        r = r[:, None]
    if w.ndim != 2:
        raise ValueError("weights and returns must be 1D or 2D")
    if w.shape[0] < 10:
        raise ValueError("Need at least 10 observations for decomposition")

    w_bar = w.mean(axis=0, keepdims=True)
    w_dyn = w - w_bar

    pnl_total = (w * r).sum(axis=1)
    pnl_static = (w_bar * r).sum(axis=1)
    pnl_dynamic = (w_dyn * r).sum(axis=1)

    sum_total = float(pnl_total.sum())
    sum_static = float(pnl_static.sum())
    sum_dynamic = float(pnl_dynamic.sum())

    if sum_total > 0.0:
        static_share = sum_static / sum_total
        dynamic_share = sum_dynamic / sum_total
    else:
        static_share = 1.0 if sum_static > sum_dynamic else 0.0
        dynamic_share = 1.0 - static_share

    sr_tot = _annualized_sharpe(pnl_total, periods_per_year)
    sr_sta = _annualized_sharpe(pnl_static, periods_per_year)
    sr_dyn = _annualized_sharpe(pnl_dynamic, periods_per_year)

    t_tot = _t_stat(pnl_total)
    t_sta = _t_stat(pnl_static)
    t_dyn = _t_stat(pnl_dynamic)

    static_dominated = bool(static_share > max_static_share or t_dyn < min_dynamic_t)
    return DecompositionResult(
        passed=not static_dominated,
        total_sharpe=sr_tot,
        static_sharpe=sr_sta,
        dynamic_sharpe=sr_dyn,
        total_t=t_tot,
        static_t=t_sta,
        dynamic_t=t_dyn,
        static_pnl_share=float(static_share),
        dynamic_pnl_share=float(dynamic_share),
        static_dominated=static_dominated,
    )
