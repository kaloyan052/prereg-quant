# `prereg-quant`

**Pre-registered quantitative strategy falsification, static anti-leakage AST linter, and prop-firm block-bootstrap Monte Carlo simulator.**

[![CI](https://github.com/kaloyan052/prereg-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/kaloyan052/prereg-quant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Version 0.3.0](https://img.shields.io/badge/version-0.3.0-green.svg)](pyproject.toml)

Most quantitative backtests fail out of sample not because the statistical bar is too high, but because researchers silently mine until noise looks like alpha—via unlogged holdout peeks, timestamp/timezone mismatches, `shift(1)` zero-latency illusions, PnL clipping, static market-beta disguised as timing skill, and deterministic drawdown curves that ignore trailing prop-firm rules.

`prereg-quant` is a standalone, dependency-light (`numpy` + `scipy`, with a stdlib-only AST linter & CLI) Python toolkit built around an empirical falsification archive of **180 quantitative strategy families**.

- **Forensic Benchmark Essay:** [Why 99% of Quantitative Strategies and AI Trading Agents Fail (180-Family Audit)](docs/FORENSIC_BENCHMARK_180_FAMILIES.md)
- **Live Interactive Prop-Firm Simulator:** [EvalOS — Zero-Build Monte Carlo Risk Engine](https://kaloyan052.github.io/evalos/)

---

## Why 180 Strategy Families Failed (`data/deathdiag_180_anonymized.csv`)

In an internal multi-year falsification audit across **180 strategy families** (`101` independently audited second-edge families, `12` baseline variants, and `67` unaudited miner runs)—full write-up in [`docs/FORENSIC_BENCHMARK_180_FAMILIES.md`](docs/FORENSIC_BENCHMARK_180_FAMILIES.md):

![Death Taxonomy Across 180 Strategy Families](assets/death_taxonomy_180.png)

### Honest Benchmark Summary

| Group | `n` | `a` (No Signal) | `a'` (Weak Gross) | `b` (Cost-Bound) | `v` (Power-Short) | `g` (Early Decay) |
|---|---:|---:|---:|---:|---:|---:|
| **Audited Second-Edge** | **101** | **49 (49%)** | **13 (13%)** | **8 (8%)** | **16 (16%)** | **15 (15%)** |
| **Baseline Variants** | 12 | 5 | 2 | 1 | 4 | 0 |
| **Unaudited Miner Runs** | 67 | 50 (75%) | 2 | 1 | 11 (16%) | 3 |
| **Total** | **180** | **104** | **17** | **10** | **31** | **18** |

Key empirical takeaways:
- **62% had nothing to find (`a + a'`):** In the 101 audited second-edge families, 62 failed even before full execution costs.
- **No surplus at the statistical bar:** Across the 90 audited second-edge families with recorded net statistics, `71` fell below `1.28` (vs. `81` expected under pure `N(0, 1)` luck), `15` sat in `1.28–2.0` (vs. `~7.0`), and only `4` reached `>= 2.0` (vs. `~2.1` expected by chance)—each failing an independent holdout, cost, or increment check.
- **Passing early data predicted nothing (`g`):** Out of **18** families that passed an early window (`>= 2.0`), **17 died** in subsequent data; the later-window median statistic across early passers was **`-0.12`** (mean `-0.39`).

---

## Architecture

```text
prereg_quant/
├── lock.py      # SHA-256 spec lock, canonical JSON, append-only hash-chained PreRegLedger & holdout seal/unlock audit
├── ots.py       # Stdlib-only Bitcoin OpenTimestamps anchoring client & cryptographic receipt binding verifier
├── death_map.py # 180-family empirical survival/death-taxonomy diagnostic, N(0,1) null tail check & mechanism ranking
├── gates.py     # Stationary block bootstrap, Hansen SPA (2005), Harvey-Liu thresholds, clock scan, shift(1) vs shift(2), static/dynamic decomposition
├── prop_mc.py   # Block-bootstrap Evaluation + Funded-to-First-Payout simulator (STATIC & EOD_TRAILING, daily limit, consistency cap, fee/$1K max DD)
├── linter.py    # Stdlib-only AST + regex static anti-leakage analyzer (5 rules + syntax check)
└── cli.py       # CLI entrypoint (`lint`, `verify-ledger`, `stamp`, `verify-stamp`, `death-map`)
.github/workflows/
├── ci.yml                        # Python 3.10 & 3.12 pytest + strict AST lint CI
└── prereg-guard-template.yml     # Copy-paste GitHub Action template for external quant research repos
docs/
└── FORENSIC_BENCHMARK_180_FAMILIES.md  # Full technical essay on the 180-family falsification archive
data/
└── deathdiag_180_anonymized.csv        # Anonymized 180-family falsification taxonomy preserving exact aggregate counts
examples/
└── reproduce_falsification.py          # Offline script reproducing summary stats & dark-mode charts in assets/
tests/
└── test_prereg_quant.py                # Pytest suite covering ledger tamper detection, SPA, latency guards, MC invariants, AST linter & CLI
```

---

## Installation

Direct 1-line install from GitHub (core statistical, Monte Carlo, AST linter & CLI):

```bash
pip install git+https://github.com/kaloyan052/prereg-quant.git
```

Or install from a local clone (with dev/test dependencies):

```bash
pip install -e ".[dev]"
```

Pre-built wheel (`.whl`) and source distribution (`.tar.gz`) binaries are attached to each [GitHub Release](https://github.com/kaloyan052/prereg-quant/releases).

---

## Anti-Leakage AST Linter & GitHub Action

Catch the most common backtest lookahead, truncation, and credential leaks in CI before a strategy ever touches holdout data:

| Rule | Severity | What It Catches |
|---|---|---|
| `SHIFT1_LATENCY_RISK` | `WARNING` | `.shift(1)` in signal/weight/return multiplication without `# latency-ok` |
| `PNL_CLIP_TRAP` | `ERROR` | `.clip()` or `np.clip()` applied to `pnl`, `ret`, `return`, `equity`, `r_net`, or `r_gross` |
| `EXCHANGE_CAL_MISSING_START` | `ERROR` | `exchange_calendars` `get_calendar(...)` / `.sessions_in_range()` / `.schedule()` missing explicit `start=` |
| `HOLDOUT_DATE_LITERAL` | `WARNING` | Date literals `>= 2021-` in discovery code without `# holdout-sealed` or `confirm_lock` |
| `SECRET_LEAK` | `ERROR` | Hardcoded API keys / tokens (`sk-`, `ghp_`, `AKIA`, Telegram bot tokens) |

### CLI Quickstart

```bash
# Lint a strategy directory (exit 0 clean, exit 1 on errors — or warnings under --strict)
prereg-quant lint strategies/ --strict

# Machine-readable JSON output for CI annotations
prereg-quant lint strategies/ --strict --json

# Verify SHA-256 hash-chain and holdout lifecycle of a PreRegLedger file (JSON or JSONL)
prereg-quant verify-ledger prereg/ledger.jsonl

# Anchor a verified ledger head digest to Bitcoin OpenTimestamps (or test offline with --offline-dry-run)
prereg-quant stamp prereg/ledger.jsonl --out prereg/ledger.ots.json --offline-dry-run

# Verify that an on-disk ledger matches its saved OpenTimestamps receipt
prereg-quant verify-stamp prereg/ledger.jsonl prereg/ledger.ots.json

# Run the 180-family empirical death-map diagnostic (Markdown or --json)
prereg-quant death-map
prereg-quant death-map data/deathdiag_180_anonymized.csv --json
```

Or run via module invocation without installing console scripts:

```bash
python -m prereg_quant.cli lint prereg_quant --strict
```

### Drop-In GitHub Action

Copy [`.github/workflows/prereg-guard-template.yml`](.github/workflows/prereg-guard-template.yml) into `.github/workflows/prereg-guard.yml` in your own research repository to fail PRs automatically on leakage bugs or tampered pre-registration ledgers.

---

## Quickstart

### 1. Cryptographic Pre-Registration & Holdout Audit Trail (`prereg_quant.lock`)

```python
from prereg_quant import PreRegLedger, PreRegSpec

ledger = PreRegLedger()
spec = PreRegSpec(
    family_id="SYNTH_MOM_01",
    hypothesis="Cross-sectional momentum net of realistic spread",
    universe=["ASSET_A", "ASSET_B"],
    discovery_window=("2012-01-01", "2020-12-31"),
    holdout_window=("2021-01-01", "2025-12-31"),
    cells=[{"lookback": 5}, {"lookback": 20}],
    cost_model={"round_trip_bp": 4.0},
)

lock = ledger.register_family("SYNTH_MOM_01", spec)
ledger.seal_holdout("SYNTH_MOM_01", "2021-01-01", "2025-12-31", dataset_digest="sha256:...")
ledger.record_evaluation("SYNTH_MOM_01", "DISCOVERY", {"spa_z1": 2.35})

# Holdout results are rejected until explicitly unlocked with an audit trail
ledger.unlock_holdout("SYNTH_MOM_01", reason="Discovery SPA passed", approved_by="risk_committee")
ledger.record_evaluation("SYNTH_MOM_01", "HOLDOUT", {"holdout_t": 2.41})

assert ledger.verify().ok
```

### 2. Anti-Leakage & Multiple-Testing Gates (`prereg_quant.gates`)

```python
import numpy as np
from prereg_quant import (
    causal_latency_check,
    clock_alignment_scan,
    hansen_spa,
    harvey_liu_threshold,
    static_vs_dynamic_decomposition,
)

rng = np.random.default_rng(7)
excess_matrix = rng.normal(0.0, 0.01, size=(1000, 12))

spa = hansen_spa(excess_matrix, n_reps=2000, avg_block=10.0, seed=7)
t_bar = harvey_liu_threshold(n_trials=179, alpha=0.05, two_sided=False, method="bonferroni")
print(f"SPA consistent p={spa.p_consistent:.3f}, z1={spa.z1:.2f} | Harvey-Liu bar={t_bar:.2f}")
```

Key anti-leakage checks included in `gates.py`:
- **`hansen_spa`**: Hansen (2005) Superior Predictive Ability test using Politis–Romano (1994) stationary block bootstrap and studentized consistent recentering.
- **`harvey_liu_threshold`**: Multiple-testing adjusted `t` bars (`bonferroni`, `sidak`, `bhy`).
- **`clock_alignment_scan`**: Cross-correlation lag scan across local offsets and `±60` bar DST/timezone shifts.
- **`fill_shift_sensitivity`**: Compares baseline returns vs. `+1`-bar delayed entry fills.
- **`causal_latency_check`**: Guards against `shift(1)` zero-latency execution artifacts on close-to-close returns by requiring survival at causal `shift(2)`.
- **`static_vs_dynamic_decomposition`**: Decomposes weights `w(t) = w_bar + (w(t) - w_bar)` to expose strategies driven by static beta rather than dynamic timing.

### 3. Prop-Firm Block-Bootstrap Monte Carlo (`prereg_quant.prop_mc`)

Explore interactively in the browser with [EvalOS](https://kaloyan052.github.io/evalos/) or run directly in Python:

![Prop-Firm MC Drawdown vs Backtest](assets/mc_drawdown_vs_backtest.png)

```python
import numpy as np
from prereg_quant import PropRules, simulate_prop_lifecycle

daily_r = np.random.default_rng(42).normal(0.06, 1.0, size=1000)
rules = PropRules(
    initial_balance=100_000.0,
    eval_target_pct=0.10,
    eval_daily_loss_pct=0.03,
    eval_max_loss_pct=0.10,
    eval_drawdown_mode="EOD_TRAILING",
    eval_risk_pct=0.02,
    funded_risk_pct=0.01,
    consistency_cap=0.50,
    challenge_fee=500.0,
)

lc = simulate_prop_lifecycle(daily_r, rules, n_paths=10_000, avg_block=5.0, seed=42)
print(
    f"P(eval)={lc.p_eval_pass:.1%}, P(1st payout)={lc.p_first_payout:.1%}, "
    f"MC p95 DD={lc.eval_result.dd_p95_pct:.1%}, Fee/$1K MaxDD=${lc.fee_per_1k_max_dd_eval:.2f}"
)
```

---

## Reproducing Charts & Running Tests

```bash
pytest tests/test_prereg_quant.py
python examples/reproduce_falsification.py
python -m prereg_quant.cli lint prereg_quant --strict
```

---

## License

MIT License — see [LICENSE](LICENSE).
