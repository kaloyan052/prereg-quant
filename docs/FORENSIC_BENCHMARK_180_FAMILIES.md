# Why 99% of Quantitative Strategies and AI Trading Agents Fail: A Cryptographic Forensic Audit of 180 Strategy Families

*How unlogged multiple testing, 1-minute timestamp bugs, optimistic intrabar fills, and naive drawdown math manufacture fake alpha—and the open-source verification stack we built to kill it.*

---

Over the past year, autonomous AI coding agents have made it cheap to generate and backtest trading ideas. Give an LLM historical price data and a Python loop, and within an hour it outputs a strategy posting a 2.5 Sharpe ratio and a neat narrative explaining why institutions leave that money on the table.

Then you deploy it—or test it out-of-sample—and it dies immediately.

Most observers blame "market efficiency" or "regime shifts." When we subjected our research archive—**180 itemized strategy families** and roughly **700,000 parameterized combinations** (including ~684,000 historical grid trials) across equity indices, FX, commodities, rates, single stocks, and crypto—to a cryptographic and microstructural forensic audit (`DEATHDIAG01`), we found something sharper: **almost none of the dead strategies ever had a real, tradable edge.**

The bottleneck in AI quantitative research is not idea generation. It is **adversarial falsification**.

---

## 1. The Forensic Dataset: 180 Families Under One Mechanical Taxonomy

In December 2026, we consolidated every non-proprietary research record across our lab into a mechanical audit (`DEATHDIAG01`). Each of the **180 itemized strategy families** fell into one of three cohorts:

- **101 second-edge families** audited or measured under a unified adversarial standard.
- **12 single-rule baseline variants** tested on increments over an existing baseline.
- **67 exploratory runs** evaluated at reported headline statistics (often best-of-many grid maxima—for example, a `t = 2.93` headline drawn from 1,008 configurations).

Every audited family was classified mechanically into five mutually exclusive failure modes:

| Death Kind | Mechanical Definition | Audited 2nd-Edge (`n = 101`) | Share |
| :--- | :--- | :---: | :---: |
| **`a` (No signal)** | Gross zero-cost statistic `< 1.0` | **49** | **49%** |
| **`a'` (Weak gross)** | Gross `1.0-2.0`, net `< 1.28` | **13** | **13%** |
| **`b` (Cost-bound)** | Zero-cost statistic `>= 2.0`, net `< 1.28` | **8** | **8%** |
| **`v` (Power-short)** | Net statistic `>= 1.28`, fails deployment bar | **16** | **16%** |
| **`g` (Decay)** | Early window `>= 2.0`, later window `< 1.28` | **15** | **15%** |

Two facts jump off that table immediately:

1. **62% (`49 + 13` out of `101`) had zero or negligible gross signal even at zero transaction cost.** No execution optimization or lower-fee broker could rescue them.
2. **Only 8% (`8` families) died on execution costs alone**—and six required a venue **2.1x to 15x cheaper** than institutional retail/prop CFD spreads. The sole family near the 2x threshold failed its matched placebo test anyway: two-day-old reference levels performed just as well as yesterday's levels.

### Observed Survivors vs. Pure Chance

To test whether our statistical bar was too harsh, we compared the net statistics of **90 measured second-edge families** (using the later out-of-sample window for early-window passers) against pure `N(0, 1)` noise:

| Net Statistic Bucket | Observed (`n = 90`) | Null Expectation |
| :--- | :---: | :---: |
| **Median** | **+0.27** | 0.00 |
| **`< 1.28`** | **71** | 81 |
| **`1.28 - 2.0` (Near misses)** | **15** | ~7.0 |
| **`>= 2.0` (At the bar)** | **4** | ~2.1 |

At `>= 2.0`, there is **no statistical surplus** (4 observed vs. 2.1 by chance), and all four nominal passers failed independent downstream gates (weak blind holdout, insignificant incremental contribution, benchmark underperformance, or real measured spread drag). Stripping out correlated crypto-trend duplicates and index-beta artifacts in the `1.28-2.0` band leaves roughly **5 independent weak effects** (implied annual Sharpe `~0.3-0.6`).

Meanwhile, among 41 families with recorded zero-cost statistics, the median gross statistic was **+1.23**, with **27% (11/41)** clearing `2.0` against 2.3% by luck. Gross structure *does* exist—1–2 basis points per trade around opens, closes, and previous-day levels—but execution costs turn it into dust.

---

## 2. The Early-Window Illusion: 17 of 18 "Winners" Died Out-of-Sample

Across our archive, **18 strategy families** passed an early discovery window (typically 1993–2012) with a net statistic **`>= 2.0`**—including rules scoring `t = 3.48`, `t = 3.29`, `t = 3.13`, and `t = 3.77`.

When frozen and tested on later out-of-sample data:

- **17 of 18 died.**
- **Later-window median statistic: `−0.12`.**
- **Later-window mean statistic: `−0.39`.**
- The single statistical survivor out of 18—a crypto momentum rule—was killed by real measured execution costs (`3.21–4.91 bp` round-trip vs. `<= 1.75 bp` required).

Compare this **~100% shrinkage** to McLean and Pontiff's (2016) **−58% post-publication decay** in academic anomalies. Searching harder on old data buys false early-window winners, not edges.

Popular retail frameworks fared even worse: causal, non-repainting versions of widely marketed retail smart-money setups turned **negative in every audited case** (`t = −0.68` to `−9.2`), and testing 120 variants of "zero-expectancy protective hedges" alongside a positive baseline lowered 36-month expected value in **120 of 120 configurations**.

---

## 3. The Microstructure Mirage: How Silent Bugs Masquerade as Alpha

Why do naive backtests and AI coding agents consistently manufacture Sharpe 2.0–3.5 ghosts? Almost every phantom edge that cleared a simple t-test died from a **deterministic physical or data bug**:

### 1. The 1-Minute Bar-Clock and Timezone Trap
A strategy tested on continuous M1 index data posted `t > 3.4` until a deterministic clock audit (`Gate G10`) checked open-spike alignment against a reference feed. The raw CSV was stamped in Chicago exchange time rather than UTC, shifting entries 5–6 hours into the afternoon halt and filling at the open of the signal bar's final minute—**one minute before the signal closed**. Shifting the fill by a single minute collapsed the net edge (`t = 0.44` down to negative at realistic broker costs).

### 2. Gap-Through Triggers and Optimistic Intrabar Collisions
Vectorized backtests routinely fill stop orders at the exact trigger price. In reality, when a bar opens beyond the trigger, longs fill at `max(trigger, open + spread) + slippage`. Under our **Gap-Dependency Ratio (`GDR = 1 − t_gap / t_naive`)**, one candidate living on gap entries plunged from **`t = 5.49` to `t = −1.40` (`GDR = 1.25`)**. Likewise, replacing optimistic same-bar tie-breaking with pessimistic stop-first evaluation and a **Rogers-Satchell Brownian-bridge probability** (`P = exp(−2 * d_o * d_c / (sigma^2 * dt))`) immediately eliminates phantom intrabar scalps.

### 3. The `shift(1)` Causal Latency Bug
On close-to-close return arrays, AI agents routinely write `signal.shift(1) * returns` assuming they prevented lookahead. Because `returns[t]` spans `close[t-1]` to `close[t]` and `signal[t]` uses `close[t]`, `shift(1)` assumes zero-latency execution at the exact instant the signal bar closes. True next-bar decision-to-fill latency requires **`shift(2)`**—a check that wiped out multiple apparent cross-sectional edges.

### 4. PnL Clipping, Static Exposure, and Fake Diversification
- **Return clipping:** Applying `.clip()` to realized portfolio returns rather than winsorizing signal inputs hides tail losses and inflates Sharpe.
- **Static mean exposure:** A commodity curve strategy (`Sharpe +1.91` early) collapsed out-of-sample (`−0.14` gross, `−0.70` net of swaps) because **68% of early profits came from static directional exposure** rather than dynamic timing (`w(t) - mean(w)`).
- **Correlated pools:** A multi-pair FX fix pool (`Sharpe 1.42` early) carried **`rho = +0.786`** pairwise correlation (`1.098` effective multiplier), collapsing to `t = 0.09` in unread prior years. Judging multi-instrument families on their **daily portfolio book (rows = dates)** eliminates artificial breadth.

---

## 4. The Prop-Firm Accounting Illusion

Even when a strategy survives clock, microstructure, and out-of-sample checks, deploying it into leveraged prop-firm accounts exposes a final blind spot: **daily reset and trailing drawdown math**.

1. **Midnight (`00:00 CE(S)T`) Reset + Rollover Widening:** A position at `−$3,500` floating loss at `23:40` on a `+$2,000` realized day sits safely above a `$97,000` day-1 floor. Carry it across midnight—where the daily limit resets against the new day's balance and spreads widen **10x** at rollover—and it breaches immediately (`$98,230 < $99,000`). Closing at `23:45` avoids the breach completely.
2. **Trailing vs. Static Floors and Consistency Caps:** Under EOD-trailing drawdowns or `50%` best-day consistency caps, symmetric risk sizing burns expected value. Asymmetric sizing—higher risk during capped evaluation attempts, followed by sharp de-risking on funded accounts—materially changes 24-month net EV.
3. **Single-Path Drawdown Complacency:** Resampling trade blocks via **stationary block bootstrap** shows that the `p95` worst-5% reshuffled drawdown path is routinely **1.5x to 2.5x deeper** than the single historical max drawdown.

---

## 5. The Architecture That Replaces Hope With Falsification

After watching 180 strategy families—and hundreds of thousands of automated parameter runs—fail to clear a unified institutional bar, we stopped treating alpha research as "finding patterns" and rebuilt it as a **three-layer falsification compiler** with an operating false-positive rate **`<= 0.17%`** on pure noise:

1. **Cryptographic Pre-Registration & Holdout Sealing (`prereg-quant`):** Hypothesis, universe, cost schedule, and parameters are hashed (`SHA-256`) into an append-only hash-chained ledger (`PreRegLedger`) before holdout execution. Any post-hoc tweak breaks the chain.
2. **Layer 1 Deterministic Physics (Absolute Veto):** Every candidate must pass clock-lag alignment (`k = 0`), `+1-bar` causal latency checks, gap-through fill pricing (`GDR <= 0.15`), Brownian-bridge intrabar checks, static-vs-dynamic decomposition, and a `>= +0.05R` bridge-weighted expectancy floor.
3. **Layer 2 Multiple-Testing Control:** Miners are evaluated across the **entire `T × K` excess-return matrix** via Hansen's (2005) consistent **SPA test** and **Romano-Wolf StepM** stationary bootstrap. Deployment requires a pre-registered combined discovery + blind holdout test (`Z >= 3.43`, holdout `z2 >= 1.28`).
4. **Layer 3 Event-by-Event Prop Accounting (`EvalOS`):** Stationary block-bootstrap simulation over real firm rules (static vs. EOD-trailing drawdowns, daily resets, consistency caps, and asymmetric sizing) verifies positive posterior `Delta EV` before risking capital.

---

## 6. Open-Sourcing the Verification Stack

Our empirical record led us to formally close **short-horizon (`<= 1 day`) price-signed rules on retail CFD prop hosts** altogether unless new information kinds or `>= 2x` cheaper execution physics appear. What the AI quant ecosystem needs is not another black-box signal bot—it is shared falsification infrastructure.

Today we are releasing two open artifacts from this work:

- **`prereg-quant` (MIT-Licensed Python Package):** Standalone implementations of our SHA-256 `PreRegLedger`, Hansen SPA stationary block-bootstrapper, `+1-bar` latency & clock-shift detectors, static-vs-dynamic decomposition, and the anonymized 180-family `DEATHDIAG01` forensic dataset.
- **`EvalOS` (Zero-Build Interactive Monte Carlo Risk Engine):** A dark-terminal browser simulator for testing asymmetric eval/funded sizing, EOD-trailing vs. static drawdown rails, consistency caps, and `p50`/`p95` block-bootstrap drawdown distributions.

Run your next AI-discovered strategy through a pre-registered lock and a block bootstrap before you trust a single Sharpe ratio. The market is already an adversarial falsification engine—it is much cheaper to build one on your laptop first.
---

## Reproducing the Data & Open Artifacts

- **Repository (`prereg-quant`, MIT License):** [github.com/kaloyan052/prereg-quant](https://github.com/kaloyan052/prereg-quant)
- **Anonymized 180-Family Dataset:** [`data/deathdiag_180_anonymized.csv`](../data/deathdiag_180_anonymized.csv)
- **Interactive Prop Monte Carlo Engine (`EvalOS`):** [kaloyan052.github.io/evalos](https://kaloyan052.github.io/evalos/)

![Death Taxonomy Across 180 Strategy Families](../assets/death_taxonomy_180.png)

![Prop-Firm MC Drawdown vs Backtest](../assets/mc_drawdown_vs_backtest.png)
