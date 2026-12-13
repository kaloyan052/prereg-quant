"""Empirical survival and death-taxonomy diagnostic over the 180-family falsification archive."""

from __future__ import annotations

import collections
import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

from scipy.stats import binomtest, norm

REQUIRED_COLUMNS: tuple[str, ...] = (
    "family_idx",
    "group",
    "mechanism_class",
    "death_kind",
    "net_stat_bucket",
)

DEATH_KIND_ORDER: tuple[str, ...] = ("a", "a_prime", "b", "v", "g")

DEATH_KIND_LABELS: dict[str, str] = {
    "a": "No Signal (gross < 1.0)",
    "a_prime": "Weak Gross (1.0-2.0, net < 1.28)",
    "b": "Cost-Bound (gross >= 2.0, net < 1.28)",
    "v": "Power-Short (net 1.28-2.0)",
    "g": "Early-Window Decay",
}

NET_STAT_BUCKET_ORDER: tuple[str, ...] = ("<0.0", "0.0_to_1.28", "1.28_to_2.0", ">=2.0", "missing")

DEFAULT_DEATH_ARCHIVE_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "deathdiag_180_anonymized.csv"
)


def resolve_default_death_archive() -> Path:
    """Resolve the bundled 180-family anonymized CSV path."""
    if DEFAULT_DEATH_ARCHIVE_PATH.exists():
        return DEFAULT_DEATH_ARCHIVE_PATH
    cwd_fallback = Path.cwd() / "data" / "deathdiag_180_anonymized.csv"
    if cwd_fallback.exists():
        return cwd_fallback
    return DEFAULT_DEATH_ARCHIVE_PATH


def load_death_archive(csv_path: str | Path | None = None) -> list[dict[str, str]]:
    """Load and schema-validate a falsification taxonomy CSV archive."""
    target = resolve_default_death_archive() if csv_path is None else Path(csv_path)
    if not target.exists():
        raise FileNotFoundError(f"Death-archive CSV does not exist: {target}")

    with target.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"CSV {target} missing required column(s): {', '.join(missing)} "
                f"(expected {list(REQUIRED_COLUMNS)})"
            )
        records: list[dict[str, str]] = []
        for row in reader:
            records.append({col: (row.get(col) or "").strip() for col in REQUIRED_COLUMNS})
    return records


def _counts_and_shares(
    counter: collections.Counter[str],
    total: int,
    *,
    canonical_order: Sequence[str] | None = None,
    labels: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    if canonical_order is not None:
        ordered_keys = list(canonical_order) + sorted(k for k in counter if k not in canonical_order)
    else:
        ordered_keys = sorted(counter, key=lambda k: (-counter[k], k))

    out: dict[str, dict[str, Any]] = {}
    for key in ordered_keys:
        cnt = int(counter.get(key, 0))
        entry: dict[str, Any] = {
            "count": cnt,
            "share": (cnt / total) if total > 0 else 0.0,
        }
        if labels is not None:
            entry["label"] = labels.get(key, key)
        out[key] = entry
    return out


def summarize_death_map(records: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Compute aggregate counts, audited second-edge breakdown, N(0,1) null tail check, and mechanism rankings."""
    for idx, rec in enumerate(records):
        for col in REQUIRED_COLUMNS:
            if col not in rec:
                raise ValueError(f"Record at index {idx} missing required key {col!r}.")

    total = len(records)
    group_counter = collections.Counter(str(r["group"]) for r in records)
    kind_counter = collections.Counter(str(r["death_kind"]) for r in records)
    mech_counter = collections.Counter(str(r["mechanism_class"]) for r in records)
    bucket_counter = collections.Counter(str(r["net_stat_bucket"]) for r in records)

    audited = [r for r in records if r["group"] == "audited_second_edge"]
    n_audited = len(audited)
    aud_kind_counter = collections.Counter(str(r["death_kind"]) for r in audited)
    aud_bucket_counter = collections.Counter(str(r["net_stat_bucket"]) for r in audited)

    aud_kinds_dict = {k: int(aud_kind_counter.get(k, 0)) for k in DEATH_KIND_ORDER}
    for extra_k in sorted(k for k in aud_kind_counter if k not in aud_kinds_dict):
        aud_kinds_dict[extra_k] = int(aud_kind_counter[extra_k])

    aud_kind_shares = {
        k: (cnt / n_audited if n_audited > 0 else 0.0) for k, cnt in aud_kinds_dict.items()
    }
    zero_edge_count = aud_kinds_dict.get("a", 0) + aud_kinds_dict.get("a_prime", 0)
    zero_edge_share = (zero_edge_count / n_audited) if n_audited > 0 else 0.0

    measured_audited = [r for r in audited if r["net_stat_bucket"] != "missing"]
    n_measured = len(measured_audited)
    n_missing = n_audited - n_measured

    observed_lt_128 = sum(1 for r in measured_audited if r["net_stat_bucket"] in ("<0.0", "0.0_to_1.28"))
    observed_128_to_20 = sum(1 for r in measured_audited if r["net_stat_bucket"] == "1.28_to_2.0")
    observed_ge_2 = sum(1 for r in measured_audited if r["net_stat_bucket"] == ">=2.0")

    p_lt_128 = float(norm.cdf(1.28))
    p_128_to_20 = float(norm.cdf(2.0) - norm.cdf(1.28))
    p_ge_2 = float(1.0 - norm.cdf(2.0))

    expected_lt_128_null = n_measured * p_lt_128
    expected_128_to_20_null = n_measured * p_128_to_20
    expected_ge_2_null = n_measured * p_ge_2

    if n_measured > 0:
        binom_p_ge_2 = float(binomtest(observed_ge_2, n_measured, p=p_ge_2, alternative="greater").pvalue)
    else:
        binom_p_ge_2 = 1.0

    # Per-mechanism_class death-cause ranking (sorted by family count desc, name asc)
    mech_rows_map: dict[str, list[Mapping[str, str]]] = collections.defaultdict(list)
    for rec in records:
        mech_rows_map[str(rec["mechanism_class"])].append(rec)

    kind_priority = {k: idx for idx, k in enumerate(DEATH_KIND_ORDER)}
    mechanism_ranking: list[dict[str, Any]] = []
    for mech_name in sorted(mech_rows_map, key=lambda m: (-len(mech_rows_map[m]), m)):
        m_rows = mech_rows_map[mech_name]
        m_cnt = len(m_rows)
        m_kinds = collections.Counter(str(r["death_kind"]) for r in m_rows)
        m_kinds_dict = {k: int(m_kinds.get(k, 0)) for k in DEATH_KIND_ORDER}
        for extra_k in sorted(k for k in m_kinds if k not in m_kinds_dict):
            m_kinds_dict[extra_k] = int(m_kinds[extra_k])

        top_kind = min(
            (k for k, c in m_kinds_dict.items() if c > 0),
            key=lambda k: (-m_kinds_dict[k], kind_priority.get(k, 999), k),
        )
        m_zero_edge = m_kinds_dict.get("a", 0) + m_kinds_dict.get("a_prime", 0)
        mechanism_ranking.append(
            {
                "mechanism_class": mech_name,
                "count": m_cnt,
                "share": (m_cnt / total) if total > 0 else 0.0,
                "audited_count": sum(1 for r in m_rows if r["group"] == "audited_second_edge"),
                "death_kinds": m_kinds_dict,
                "top_death_kind": top_kind,
                "zero_edge_share": (m_zero_edge / m_cnt) if m_cnt > 0 else 0.0,
            }
        )

    return {
        "total": total,
        "by_group": _counts_and_shares(group_counter, total),
        "by_death_kind": _counts_and_shares(
            kind_counter,
            total,
            canonical_order=DEATH_KIND_ORDER,
            labels=DEATH_KIND_LABELS,
        ),
        "by_mechanism_class": _counts_and_shares(mech_counter, total),
        "by_net_stat_bucket": _counts_and_shares(
            bucket_counter,
            total,
            canonical_order=NET_STAT_BUCKET_ORDER,
        ),
        "audited_second_edge": {
            "n": n_audited,
            "death_kinds": aud_kinds_dict,
            "death_kind_shares": aud_kind_shares,
            "zero_edge_count": zero_edge_count,
            "zero_edge_share": zero_edge_share,
            "net_stat_buckets": {
                b: int(aud_bucket_counter.get(b, 0)) for b in NET_STAT_BUCKET_ORDER
            },
        },
        "null_benchmark": {
            "n_measured": n_measured,
            "n_missing": n_missing,
            "observed_lt_128": observed_lt_128,
            "expected_lt_128_null": expected_lt_128_null,
            "observed_128_to_20": observed_128_to_20,
            "expected_128_to_20_null": expected_128_to_20_null,
            "observed_ge_2": observed_ge_2,
            "expected_ge_2_null": expected_ge_2_null,
            "p_ge_2_null": p_ge_2,
            "binom_p_ge_2_greater": binom_p_ge_2,
        },
        "mechanism_ranking": mechanism_ranking,
    }


def format_death_map_markdown(summary: Mapping[str, Any]) -> str:
    """Format a summarize_death_map() dictionary as a concise Markdown diagnostic report."""
    total = int(summary["total"])
    aud = summary["audited_second_edge"]
    nb = summary["null_benchmark"]

    lines: list[str] = [
        f"# Empirical Death-Map Diagnostic ({total} Strategy Families)",
        "",
        "## Group Breakdown",
        "",
        "| Group | Count | Share |",
        "|---|---:|---:|",
    ]
    for grp, info in summary["by_group"].items():
        lines.append(f"| `{grp}` | {info['count']} | {info['share']:.1%} |")

    lines.extend(
        [
            "",
            f"## Audited Second-Edge Breakdown (n = {aud['n']})",
            "",
            "| Death Kind | Meaning | Count | Share |",
            "|---|---|---:|---:|",
        ]
    )
    for kind in DEATH_KIND_ORDER:
        cnt = aud["death_kinds"].get(kind, 0)
        shr = aud["death_kind_shares"].get(kind, 0.0)
        lbl = DEATH_KIND_LABELS.get(kind, kind)
        lines.append(f"| `{kind}` | {lbl} | {cnt} | {shr:.1%} |")

    lines.extend(
        [
            "",
            f"- **Zero-edge share (`a + a_prime`)**: {aud['zero_edge_count']}/{aud['n']} ({aud['zero_edge_share']:.1%})",
            "",
            f"## N(0, 1) Null-Benchmark Tail Check (Measured Audited n = {nb['n_measured']}, Missing = {nb['n_missing']})",
            "",
            "| Net Stat Band | Observed | Expected Under N(0, 1) |",
            "|---|---:|---:|",
            f"| `< 1.28` (Noise) | {nb['observed_lt_128']} | {nb['expected_lt_128_null']:.2f} |",
            f"| `1.28 to 2.0` (Near-Miss) | {nb['observed_128_to_20']} | {nb['expected_128_to_20_null']:.2f} |",
            f"| `>= 2.0` (Bar Tail) | {nb['observed_ge_2']} | {nb['expected_ge_2_null']:.2f} |",
            "",
            f"- **One-sided exact binomial p-value (`>= 2.0` surplus vs N(0,1))**: `{nb['binom_p_ge_2_greater']:.4f}`",
            "",
            "## Mechanism Class Death-Cause Ranking",
            "",
            "| Mechanism Class | Families | Audited | `a` | `a'` | `b` | `v` | `g` | Top Cause | Zero-Edge |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in summary["mechanism_ranking"]:
        dk = row["death_kinds"]
        lines.append(
            f"| `{row['mechanism_class']}` | {row['count']} | {row['audited_count']} | "
            f"{dk.get('a', 0)} | {dk.get('a_prime', 0)} | {dk.get('b', 0)} | "
            f"{dk.get('v', 0)} | {dk.get('g', 0)} | `{row['top_death_kind']}` | {row['zero_edge_share']:.0%} |"
        )

    return "\n".join(lines) + "\n"
