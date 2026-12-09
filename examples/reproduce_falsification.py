"""Reproduce the 180-family falsification taxonomy and prop-firm MC drawdown gap offline."""

from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prereg_quant import (  # noqa: E402
    PreRegLedger,
    PreRegSpec,
    PropRules,
    causal_latency_check,
    hansen_spa,
    harvey_liu_threshold,
    simulate_prop_lifecycle,
    simulate_stage,
    static_vs_dynamic_decomposition,
)
from prereg_quant.prop_mc import naive_backtest_max_dd_pct  # noqa: E402

BG_FIG = "#0d1117"
BG_AX = "#161b22"
GRID_COL = "#30363d"
TEXT_COL = "#e6edf3"
MUTED_COL = "#8b949e"

KIND_ORDER = ["a", "a_prime", "b", "v", "g"]
KIND_LABELS = {
    "a": "a: No Signal (gross < 1.0)",
    "a_prime": "a': Weak Gross (1.0-2.0, net < 1.28)",
    "b": "b: Cost-Bound (gross >= 2.0, net < 1.28)",
    "v": "v: Power-Short (net 1.28-2.0)",
    "g": "g: Early-Window Decay (17/18 died)",
}
KIND_COLORS = {
    "a": "#f85149",
    "a_prime": "#ff7b72",
    "b": "#d29922",
    "v": "#58a6ff",
    "g": "#bc8cff",
}


def load_anonymized_taxonomy(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot_death_taxonomy(rows: list[dict[str, str]], out_path: Path) -> None:
    """Render two-panel dark-mode chart of 180 family death causes and N(0,1) null comparison."""
    groups = ["audited_second_edge", "unaudited_miner", "baseline_variant"]
    group_titles = {
        "audited_second_edge": "Audited 2nd-Edge\n(n = 101)",
        "unaudited_miner": "Unaudited Miner Runs\n(n = 67)",
        "baseline_variant": "Baseline Variants\n(n = 12)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(BG_FIG)

    for ax in (ax1, ax2):
        ax.set_facecolor(BG_AX)
        ax.tick_params(colors=TEXT_COL, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color(GRID_COL)
        ax.grid(axis="x" if ax is ax1 else "y", color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)

    y_pos = np.arange(len(groups))[::-1]
    lefts = np.zeros(len(groups))

    for kind in KIND_ORDER:
        counts = np.array(
            [sum(1 for r in rows if r["group"] == g and r["death_kind"] == kind) for g in groups],
            dtype=float,
        )
        bars = ax1.barh(
            y_pos,
            counts,
            left=lefts,
            height=0.52,
            color=KIND_COLORS[kind],
            edgecolor=BG_FIG,
            linewidth=1.0,
            label=KIND_LABELS[kind],
        )
        for i, c in enumerate(counts):
            if c >= 4:
                ax1.text(
                    lefts[i] + c / 2.0,
                    y_pos[i],
                    f"{int(c)}",
                    ha="center",
                    va="center",
                    color="#0d1117",
                    fontweight="bold",
                    fontsize=10,
                )
        lefts += counts

    # Annotate total and zero-edge % on right edge of audited bar
    for i, g in enumerate(groups):
        tot = int(lefts[i])
        zero_edge = sum(1 for r in rows if r["group"] == g and r["death_kind"] in ("a", "a_prime"))
        pct = 100.0 * zero_edge / tot if tot else 0.0
        ax1.text(
            tot + 1.8,
            y_pos[i],
            f"{zero_edge}/{tot} ({pct:.0f}% zero-edge)",
            va="center",
            ha="left",
            color=MUTED_COL,
            fontsize=9.5,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([group_titles[g] for g in groups], color=TEXT_COL, fontsize=10.5, fontweight="bold")
    ax1.set_xlim(0, 144)
    ax1.set_xlabel("Strategy Family Count", color=TEXT_COL, fontsize=10.5)
    ax1.set_title("180 Strategy Families by Audited Failure Mode", color=TEXT_COL, fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(
        loc="lower right",
        facecolor=BG_FIG,
        edgecolor=GRID_COL,
        labelcolor=TEXT_COL,
        fontsize=8.8,
        framealpha=0.95,
    )

    # Panel 2: Audited 2nd-edge recorded net stats (n=90) vs N(0, 1) null expectation
    audited_with_stat = [
        r for r in rows if r["group"] == "audited_second_edge" and r["net_stat_bucket"] != "missing"
    ]
    obs_lt_128 = sum(1 for r in audited_with_stat if r["net_stat_bucket"] in ("<0.0", "0.0_to_1.28"))
    obs_128_20 = sum(1 for r in audited_with_stat if r["net_stat_bucket"] == "1.28_to_2.0")
    obs_ge_20 = sum(1 for r in audited_with_stat if r["net_stat_bucket"] == ">=2.0")

    obs_counts = [obs_lt_128, obs_128_20, obs_ge_20]
    # N(0, 1) null expectations for n=90: P(Z < 1.28) = 89.97% (~81), P(1.28 <= Z < 2.0) = 7.75% (~7.0), P(Z >= 2.0) = 2.28% (~2.1)
    null_counts = [81.0, 7.0, 2.1]
    bins_labels = ["< 1.28\n(Noise Band)", "1.28 - 2.0\n(Near-Miss Band)", ">= 2.0\n(Bar Candidates)"]

    x = np.arange(len(bins_labels))
    w = 0.34
    b1 = ax2.bar(x - w / 2, obs_counts, width=w, color="#58a6ff", edgecolor=BG_FIG, label="Observed Audited (n = 90)")
    b2 = ax2.bar(x + w / 2, null_counts, width=w, color="#6e7681", edgecolor=BG_FIG, label="N(0, 1) Global Null Expected")

    for rect, val in zip(b1, obs_counts):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val}", ha="center", va="bottom", color=TEXT_COL, fontweight="bold", fontsize=10)
    for rect, val in zip(b2, null_counts):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", color=MUTED_COL, fontsize=9.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(bins_labels, color=TEXT_COL, fontsize=10)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Family Count (n = 90 with recorded net stat)", color=TEXT_COL, fontsize=10.5)
    ax2.set_title("Net Statistic Distribution vs. N(0, 1) Luck", color=TEXT_COL, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9.2)

    fig.suptitle(
        "Empirical Falsification Archive: Why 180 Quantitative Strategy Families Failed",
        color=TEXT_COL,
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Anonymized aggregate counts from 180 strategy families (101 audited 2nd-edge, 67 unaudited miner runs, 12 baseline variants). Early-passers later-window median: -0.12.",
        ha="center",
        color=MUTED_COL,
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)


def plot_mc_drawdown_vs_backtest(daily_r: np.ndarray, out_path: Path) -> dict[str, float]:
    """Render two-panel dark-mode chart showing naive backtest DD vs MC distribution & risk scaling."""
    eval_risk = 0.015
    eval_horizon = 60
    # Compare naive 60-day historical window max DD (median across non-overlapping windows) vs 10,000-path block bootstrap
    n_win = len(daily_r) // eval_horizon
    window_dds = [
        naive_backtest_max_dd_pct(daily_r[i * eval_horizon : (i + 1) * eval_horizon], eval_risk) * 100.0
        for i in range(n_win)
    ]
    naive_dd_pct = float(np.median(window_dds))

    mc_static = simulate_stage(
        daily_r,
        risk_pct=eval_risk,
        target_pct=0.10,
        daily_loss_pct=0.03,
        max_loss_pct=0.10,
        drawdown_mode="STATIC",
        horizon_days=eval_horizon,
        consistency_cap=0.50,
        n_paths=10_000,
        avg_block=5.0,
        seed=42,
    )
    mc_eod = simulate_stage(
        daily_r,
        risk_pct=eval_risk,
        target_pct=0.10,
        daily_loss_pct=0.03,
        max_loss_pct=0.10,
        drawdown_mode="EOD_TRAILING",
        horizon_days=eval_horizon,
        consistency_cap=0.50,
        n_paths=10_000,
        avg_block=5.0,
        seed=42,
    )

    risk_grid = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030]
    p_eval_list, p_payout_list, p_bust_list, ev_list = [], [], [], []
    for rk in risk_grid:
        rules = PropRules(
            initial_balance=100_000.0,
            eval_risk_pct=rk,
            funded_risk_pct=min(rk * 0.5, 0.0125),
            eval_drawdown_mode="EOD_TRAILING",
            funded_drawdown_mode="EOD_TRAILING",
            challenge_fee=500.0,
        )
        lc = simulate_prop_lifecycle(daily_r, rules, n_paths=6000, avg_block=5.0, seed=101)
        p_eval_list.append(lc.p_eval_pass * 100.0)
        p_payout_list.append(lc.p_first_payout * 100.0)
        p_bust_list.append(lc.eval_result.p_bust * 100.0)
        ev_list.append(lc.expected_net_ev_usd)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.patch.set_facecolor(BG_FIG)
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_AX)
        ax.tick_params(colors=TEXT_COL, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color(GRID_COL)
        ax.grid(True, color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.65)
        ax.set_axisbelow(True)

    dd_pct = mc_eod.path_max_dd_pct * 100.0
    bins = np.linspace(0.0, 14.0, 32)
    ax1.hist(dd_pct, bins=bins, density=True, color="#58a6ff", alpha=0.55, edgecolor=BG_FIG, label="MC EOD Trailing Paths (10,000)")
    ax1.axvline(naive_dd_pct, color="#3fb950", linestyle="-", linewidth=2.4, label=f"Naive 60d Median Window DD: {naive_dd_pct:.2f}%")
    ax1.axvline(mc_eod.dd_p50_pct * 100.0, color="#d29922", linestyle="--", linewidth=2.2, label=f"MC p50 Worst DD: {mc_eod.dd_p50_pct*100:.2f}%")
    ax1.axvline(mc_eod.dd_p95_pct * 100.0, color="#f85149", linestyle="-.", linewidth=2.2, label=f"MC p95 Worst DD: {mc_eod.dd_p95_pct*100:.2f}%")
    ax1.axvline(10.0, color="#bc8cff", linestyle=":", linewidth=2.0, label="Max Loss Breach Limit (10.0%)")

    ax1.set_title("Naive 60d Window DD vs. 10,000-Path Block-Bootstrap DD", color=TEXT_COL, fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_xlabel("Maximum Path Drawdown (% of Initial $100K)", color=TEXT_COL, fontsize=10.5)
    ax1.set_ylabel("Probability Density", color=TEXT_COL, fontsize=10.5)
    ax1.set_xlim(0.0, 14.5)
    ax1.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=8.8)

    # Panel 2: Lifecycle pass/payout/bust probabilities vs eval risk per trade
    risk_pct_labels = [rk * 100.0 for rk in risk_grid]
    ax2.plot(risk_pct_labels, p_eval_list, marker="o", linewidth=2.2, color="#58a6ff", label="P(Pass Evaluation) %")
    ax2.plot(risk_pct_labels, p_payout_list, marker="s", linewidth=2.2, color="#3fb950", label="P(Eval + First Payout) %")
    ax2.plot(risk_pct_labels, p_bust_list, marker="^", linewidth=2.2, color="#f85149", label="P(Eval Bust) %")

    ax2_ev = ax2.twinx()
    ax2_ev.plot(risk_pct_labels, ev_list, marker="D", linestyle="--", linewidth=2.0, color="#d29922", label="Expected Net EV ($)")
    ax2_ev.tick_params(colors="#d29922", labelsize=10)
    ax2_ev.set_ylabel("Expected Net EV per Attempt ($)", color="#d29922", fontsize=10.5)
    ax2_ev.spines["right"].set_color(GRID_COL)
    ax2_ev.spines["top"].set_color(GRID_COL)

    ax2.set_title("Prop Lifecycle Funnel & Net EV Across Eval Risk Sizing", color=TEXT_COL, fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Evaluation Risk per Active Day (% of $100K)", color=TEXT_COL, fontsize=10.5)
    ax2.set_ylabel("Outcome Probability (%)", color=TEXT_COL, fontsize=10.5)
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_ev.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=8.8)

    fig.suptitle(
        "Prop-Firm Monte Carlo Reality Check: Stationary Block Bootstrap (10,000 Paths)",
        color=TEXT_COL,
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        f"Synthetic positive-expectancy R stream (mean +0.06R, 10% EOD trailing DD, 3% daily limit, 50% consistency cap). Fee per 1K max DD: 50 USD | Static pass {mc_static.p_pass:.1%} vs EOD {mc_eod.p_pass:.1%}.",
        ha="center",
        color=MUTED_COL,
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)

    return {
        "naive_dd_pct": naive_dd_pct,
        "mc_static_p_pass": mc_static.p_pass,
        "mc_eod_p_pass": mc_eod.p_pass,
        "mc_eod_p_bust": mc_eod.p_bust,
        "mc_eod_dd_p50_pct": mc_eod.dd_p50_pct * 100.0,
        "mc_eod_dd_p95_pct": mc_eod.dd_p95_pct * 100.0,
    }


def main() -> None:
    csv_path = REPO_ROOT / "data" / "deathdiag_180_anonymized.csv"
    rows = load_anonymized_taxonomy(csv_path)
    grp_counts = collections.Counter(r["group"] for r in rows)
    audited_kinds = collections.Counter(r["death_kind"] for r in rows if r["group"] == "audited_second_edge")
    audited_stats = collections.Counter(r["net_stat_bucket"] for r in rows if r["group"] == "audited_second_edge")

    print("=== DEATHDIAG 180-Family Anonymized Archive ===")
    print(f"Total families: {len(rows)}")
    print(f"Group counts: {dict(grp_counts)}")
    print(f"Audited 2nd-edge kinds (n=101): {dict(audited_kinds)}")
    zero_edge = audited_kinds["a"] + audited_kinds["a_prime"]
    print(f"Zero-edge audited share (a + a_prime): {zero_edge}/101 ({zero_edge / 101:.1%})")
    print(f"Audited net stat buckets: {dict(audited_stats)}")

    # 1. Pre-registration ledger demo
    ledger = PreRegLedger()
    spec = PreRegSpec(
        family_id="DEMO_SYNTH_MOM_01",
        hypothesis="Synthetic demeaned signal survival under causal +1-bar latency",
        universe=["SYNTH_IDX"],
        discovery_window=("2010-01-01", "2020-12-31"),
        holdout_window=("2021-01-01", "2025-12-31"),  # holdout-sealed
        cells=[{"lookback": k} for k in (5, 10, 20, 40)],
        cost_model={"round_trip_r": 0.02},
    )
    lock_entry = ledger.register_family("DEMO_SYNTH_MOM_01", spec)
    ledger.seal_holdout("DEMO_SYNTH_MOM_01", "2021-01-01", "2025-12-31", "sha256:demo_dataset")  # holdout-sealed

    # 2. Synthetic anti-leakage + SPA demo (no proprietary data)
    rng = np.random.default_rng(2026)
    n_days = 1500
    base_ret = rng.normal(0.0, 0.01, n_days)
    # Plant a noisy spurious grid vs a weak signal
    grid_excess = rng.normal(-0.0002, 0.01, (n_days, 8))
    spa = hansen_spa(grid_excess, n_reps=1000, avg_block=10.0, seed=7)
    hlz_bar = harvey_liu_threshold(179, alpha=0.05, two_sided=False, method="bonferroni")

    # Plant a shift(1)-only latency illusion vs true signal
    signals = rng.choice([-1.0, 1.0], size=n_days)
    returns_illusion = np.zeros(n_days)
    returns_illusion[1:] = 0.002 * signals[:-1] + rng.normal(0.0, 0.01, n_days - 1)
    lat = causal_latency_check(signals, returns_illusion, min_lag=2)

    # Static vs dynamic decomposition on a positive drift asset with constant bias
    w_biased = 0.70 + 0.30 * rng.choice([-1.0, 1.0], size=n_days)
    r_drift = 0.0005 + rng.normal(0.0, 0.01, n_days)
    decomp = static_vs_dynamic_decomposition(w_biased, r_drift)

    ledger.record_evaluation("DEMO_SYNTH_MOM_01", "DISCOVERY", {"spa_p": spa.p_consistent, "spa_z1": spa.z1})
    verify = ledger.verify()

    print("\n=== Anti-Leakage & Falsification Gates Demo ===")
    print(f"PreRegLedger verified: ok={verify.ok}, entries={verify.n_entries}, spec_hash={lock_entry.spec_hash[:16]}...")
    print(f"Null Grid Hansen SPA (K=8): t_spa={spa.t_spa:.3f}, p_consistent={spa.p_consistent:.3f}, z1={spa.z1:.3f}")
    print(f"Harvey-Liu M=179 one-sided alpha=0.05 bar: t >= {hlz_bar:.2f}")
    print(f"Causal latency illusion test: t_lag1={lat.t_lag1:.2f} vs t_lag2={lat.t_lag2:.2f} (fragile={lat.latency_fragile}, passed={lat.passed})")
    print(f"Static vs Dynamic decomposition: static_share={decomp.static_pnl_share:.1%}, dynamic_t={decomp.dynamic_t:.2f} (passed={decomp.passed})")

    # 3. Prop MC + charts
    daily_r_edge = rng.normal(0.06, 1.0, size=1000)
    death_chart = REPO_ROOT / "assets" / "death_taxonomy_180.png"
    mc_chart = REPO_ROOT / "assets" / "mc_drawdown_vs_backtest.png"
    plot_death_taxonomy(rows, death_chart)
    mc_stats = plot_mc_drawdown_vs_backtest(daily_r_edge, mc_chart)

    print("\n=== Prop-Firm Block-Bootstrap MC Summary ===")
    print(f"Naive 60d median window DD (1.5% risk): {mc_stats['naive_dd_pct']:.2f}%")
    print(f"MC EOD Trailing DD p50={mc_stats['mc_eod_dd_p50_pct']:.2f}%, p95={mc_stats['mc_eod_dd_p95_pct']:.2f}%")
    print(f"Eval pass rate: STATIC={mc_stats['mc_static_p_pass']:.1%} vs EOD_TRAILING={mc_stats['mc_eod_p_pass']:.1%}")
    print(f"Charts generated:\n  - {death_chart} ({death_chart.stat().st_size} bytes)\n  - {mc_chart} ({mc_chart.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
