"""Pre-registered quantitative strategy falsification and prop-firm Monte Carlo toolkit."""

from prereg_quant.gates import (
    CausalLatencyResult,
    ClockAuditResult,
    DecompositionResult,
    FillShiftResult,
    SPAResult,
    causal_latency_check,
    clock_alignment_scan,
    fill_shift_sensitivity,
    hansen_spa,
    harvey_liu_threshold,
    static_vs_dynamic_decomposition,
    stationary_bootstrap_indices,
)
from prereg_quant.lock import (
    LedgerEntry,
    LedgerVerification,
    PreRegLedger,
    PreRegSpec,
    canonical_json,
    lock_spec,
    sha256_hex,
)
from prereg_quant.prop_mc import (
    DrawdownMode,
    LifecycleResult,
    PropRules,
    StageResult,
    fee_per_1k_max_dd,
    simulate_prop_lifecycle,
    simulate_stage,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CausalLatencyResult",
    "ClockAuditResult",
    "DecompositionResult",
    "DrawdownMode",
    "FillShiftResult",
    "LedgerEntry",
    "LedgerVerification",
    "LifecycleResult",
    "PreRegLedger",
    "PreRegSpec",
    "PropRules",
    "SPAResult",
    "StageResult",
    "canonical_json",
    "causal_latency_check",
    "clock_alignment_scan",
    "fee_per_1k_max_dd",
    "fill_shift_sensitivity",
    "hansen_spa",
    "harvey_liu_threshold",
    "lock_spec",
    "sha256_hex",
    "simulate_prop_lifecycle",
    "simulate_stage",
    "static_vs_dynamic_decomposition",
    "stationary_bootstrap_indices",
]
