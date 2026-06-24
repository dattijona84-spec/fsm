"""
Summarize Experiment 1 metrics into paper-ready tables.

Generates:
- Per-protocol comparison table for Baseline 1 (E2E) vs Our Method
- Macro-average summaries on common protocols and all available protocols
- CSV + Markdown outputs under experiments/results/exp1

By default, this script prefers the newest precomputed E2E SBERT metrics from
`results/exp1/psmbench_repro/sbert_eval_results.json`. If unavailable, it falls
back to raw baseline outputs and re-evaluates them with the local evaluator.

Usage:
    python experiments/scripts/exp1_kg/summarize_exp1_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import PROTOCOLS, RESULTS_DIR, load_protocol_data
from eval_triple_f1 import evaluate_single


BASELINE1_RESULTS_CANDIDATES = [
    os.path.join(RESULTS_DIR, "psmbench_repro", "sbert_eval_results.json"),
    os.path.join(RESULTS_DIR, "metrics", "baseline1_e2e_llm_metrics_charngram.json"),
    os.path.join(RESULTS_DIR, "metrics", "baseline1_e2e_llm_metrics.json"),
    os.path.join(RESULTS_DIR, "baseline_outputs", "baseline1_e2e_llm.json"),
    os.path.join(RESULTS_DIR, "baseline1_e2e_llm.json"),
]

OURS_STEP3_DIR = os.path.join(RESULTS_DIR, "step3")
CSV_OUT = os.path.join(RESULTS_DIR, "metrics", "exp1_protocol_comparison.csv")
MD_OUT = os.path.join(RESULTS_DIR, "docs", "exp1_protocol_comparison.md")
JSON_OUT = os.path.join(RESULTS_DIR, "metrics", "exp1_protocol_comparison.json")


def _find_first_existing(paths: list[str]) -> str:
    for path in paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"None of these paths exist: {paths}")


def _round4(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def _safe_metric(metrics: dict[str, Any] | None, branch: str, key: str) -> float | None:
    if not metrics:
        return None
    if branch not in metrics:
        return None
    return metrics[branch].get(key)


def _load_precomputed_metrics(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    per_protocol: dict[str, Any] = {}
    for proto, metrics in payload.get("per_protocol", {}).items():
        per_protocol[proto] = {
            "status": "ok",
            "metrics": {
                "states": metrics.get("states", {}),
                "transitions": metrics.get("transitions", {}),
                "combined_f1": metrics.get("combined_f1"),
            },
        }
    return per_protocol


def load_baseline1_metrics(path_override: str | None = None) -> tuple[dict[str, Any], str]:
    path = path_override or _find_first_existing(BASELINE1_RESULTS_CANDIDATES)

    if path.endswith("_metrics.json") or path.endswith("_metrics_charngram.json") or path.endswith("sbert_eval_results.json"):
        return _load_precomputed_metrics(path), path

    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)

    per_protocol: dict[str, Any] = {}
    for proto, data in results.items():
        extracted = data.get("extracted", {})
        ground_truth = data.get("ground_truth", {})
        if extracted.get("error"):
            per_protocol[proto] = {
                "status": "error",
                "error": extracted["error"],
            }
            continue
        per_protocol[proto] = {
            "status": "ok",
            "metrics": evaluate_single(extracted, ground_truth),
        }
    return per_protocol, path


def load_ours_metrics() -> dict[str, Any]:
    per_protocol: dict[str, Any] = {}
    for proto in PROTOCOLS:
        step3_path = os.path.join(OURS_STEP3_DIR, f"step3_fused_{proto}.json")
        if not os.path.exists(step3_path):
            per_protocol[proto] = {
                "status": "missing_step3",
            }
            continue

        with open(step3_path, "r", encoding="utf-8") as f:
            fused = json.load(f)

        ground_truth = load_protocol_data(proto)["ground_truth"]
        extracted = fused.get("state_machine", {})
        per_protocol[proto] = {
            "status": "ok",
            "metrics": evaluate_single(extracted, ground_truth),
        }
    return per_protocol


def build_rows(b1: dict[str, Any], ours: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for proto in PROTOCOLS:
        b1_entry = b1.get(proto, {"status": "missing"})
        ours_entry = ours.get(proto, {"status": "missing"})
        b1_metrics = b1_entry.get("metrics")
        ours_metrics = ours_entry.get("metrics")

        rows.append({
            "protocol": proto,
            "baseline1_status": b1_entry.get("status", "missing"),
            "ours_status": ours_entry.get("status", "missing"),
            "baseline1_state_precision": _safe_metric(b1_metrics, "states", "precision"),
            "baseline1_state_recall": _safe_metric(b1_metrics, "states", "recall"),
            "baseline1_state_f1": _safe_metric(b1_metrics, "states", "f1"),
            "baseline1_trans_precision": _safe_metric(b1_metrics, "transitions", "precision"),
            "baseline1_trans_recall": _safe_metric(b1_metrics, "transitions", "recall"),
            "baseline1_trans_f1": _safe_metric(b1_metrics, "transitions", "f1"),
            "baseline1_combined_f1": b1_metrics.get("combined_f1") if b1_metrics else None,
            "ours_state_precision": _safe_metric(ours_metrics, "states", "precision"),
            "ours_state_recall": _safe_metric(ours_metrics, "states", "recall"),
            "ours_state_f1": _safe_metric(ours_metrics, "states", "f1"),
            "ours_trans_precision": _safe_metric(ours_metrics, "transitions", "precision"),
            "ours_trans_recall": _safe_metric(ours_metrics, "transitions", "recall"),
            "ours_trans_f1": _safe_metric(ours_metrics, "transitions", "f1"),
            "ours_combined_f1": ours_metrics.get("combined_f1") if ours_metrics else None,
        })
    return rows


def compute_macro(rows: list[dict[str, Any]], prefix: str, only_common: bool) -> dict[str, float]:
    state_f1s = []
    trans_f1s = []
    combined_f1s = []
    state_ps = []
    state_rs = []
    trans_ps = []
    trans_rs = []

    for row in rows:
        if only_common and not (
            row["baseline1_status"] == "ok" and row["ours_status"] == "ok"
        ):
            continue

        if prefix == "baseline1" and row["baseline1_status"] != "ok":
            continue
        if prefix == "ours" and row["ours_status"] != "ok":
            continue

        sp = row[f"{prefix}_state_precision"]
        sr = row[f"{prefix}_state_recall"]
        sf = row[f"{prefix}_state_f1"]
        tp = row[f"{prefix}_trans_precision"]
        tr = row[f"{prefix}_trans_recall"]
        tf = row[f"{prefix}_trans_f1"]
        cf = row[f"{prefix}_combined_f1"]

        if sp is not None:
            state_ps.append(sp)
        if sr is not None:
            state_rs.append(sr)
        if sf is not None:
            state_f1s.append(sf)
        if tp is not None:
            trans_ps.append(tp)
        if tr is not None:
            trans_rs.append(tr)
        if tf is not None:
            trans_f1s.append(tf)
        if cf is not None:
            combined_f1s.append(cf)

    def avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "state_precision": avg(state_ps),
        "state_recall": avg(state_rs),
        "state_f1": avg(state_f1s),
        "trans_precision": avg(trans_ps),
        "trans_recall": avg(trans_rs),
        "trans_f1": avg(trans_f1s),
        "combined_f1": avg(combined_f1s),
        "protocol_count": len(combined_f1s),
    }


def write_csv(rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(CSV_OUT), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(CSV_OUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            normalized = {
                key: _round4(value) if isinstance(value, float) else value
                for key, value in row.items()
            }
            writer.writerow(normalized)


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def write_markdown(
    rows: list[dict[str, Any]],
    baseline1_all: dict[str, float],
    ours_all: dict[str, float],
    baseline1_common: dict[str, float],
    ours_common: dict[str, float],
    baseline1_source: str,
) -> None:
    os.makedirs(os.path.dirname(MD_OUT), exist_ok=True)

    lines: list[str] = []
    lines.append("# Experiment 1 Protocol Comparison")
    lines.append("")
    lines.append(f"> Baseline/E2E source: `{baseline1_source}`")
    lines.append("")
    lines.append("## Per-Protocol Combined View")
    lines.append("")
    lines.append("| Protocol | E2E State-P | E2E State-R | E2E State-F1 | E2E Trans-P | E2E Trans-R | E2E Trans-F1 | E2E Combined | Ours State-P | Ours State-R | Ours State-F1 | Ours Trans-P | Ours Trans-R | Ours Trans-F1 | Ours Combined |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            "| {protocol} | {b_sp} | {b_sr} | {b_sf} | {b_tp} | {b_tr} | {b_tf} | {b_cf} | {o_sp} | {o_sr} | {o_sf} | {o_tp} | {o_tr} | {o_tf} | {o_cf} |".format(
                protocol=row["protocol"],
                b_sp=_fmt(row["baseline1_state_precision"]),
                b_sr=_fmt(row["baseline1_state_recall"]),
                b_sf=_fmt(row["baseline1_state_f1"]),
                b_tp=_fmt(row["baseline1_trans_precision"]),
                b_tr=_fmt(row["baseline1_trans_recall"]),
                b_tf=_fmt(row["baseline1_trans_f1"]),
                b_cf=_fmt(row["baseline1_combined_f1"]),
                o_sp=_fmt(row["ours_state_precision"]),
                o_sr=_fmt(row["ours_state_recall"]),
                o_sf=_fmt(row["ours_state_f1"]),
                o_tp=_fmt(row["ours_trans_precision"]),
                o_tr=_fmt(row["ours_trans_recall"]),
                o_tf=_fmt(row["ours_trans_f1"]),
                o_cf=_fmt(row["ours_combined_f1"]),
            )
        )

    lines.append("")
    lines.append("## Macro Summary")
    lines.append("")
    lines.append("| Scope | Method | #Protocols | State-P | State-R | State-F1 | Trans-P | Trans-R | Trans-F1 | Combined F1 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| All available | E2E | {baseline1_all['protocol_count']} | {baseline1_all['state_precision']:.4f} | {baseline1_all['state_recall']:.4f} | {baseline1_all['state_f1']:.4f} | {baseline1_all['trans_precision']:.4f} | {baseline1_all['trans_recall']:.4f} | {baseline1_all['trans_f1']:.4f} | {baseline1_all['combined_f1']:.4f} |"
    )
    lines.append(
        f"| All available | Ours | {ours_all['protocol_count']} | {ours_all['state_precision']:.4f} | {ours_all['state_recall']:.4f} | {ours_all['state_f1']:.4f} | {ours_all['trans_precision']:.4f} | {ours_all['trans_recall']:.4f} | {ours_all['trans_f1']:.4f} | {ours_all['combined_f1']:.4f} |"
    )
    lines.append(
        f"| Common protocols only | E2E | {baseline1_common['protocol_count']} | {baseline1_common['state_precision']:.4f} | {baseline1_common['state_recall']:.4f} | {baseline1_common['state_f1']:.4f} | {baseline1_common['trans_precision']:.4f} | {baseline1_common['trans_recall']:.4f} | {baseline1_common['trans_f1']:.4f} | {baseline1_common['combined_f1']:.4f} |"
    )
    lines.append(
        f"| Common protocols only | Ours | {ours_common['protocol_count']} | {ours_common['state_precision']:.4f} | {ours_common['state_recall']:.4f} | {ours_common['state_f1']:.4f} | {ours_common['trans_precision']:.4f} | {ours_common['trans_recall']:.4f} | {ours_common['trans_f1']:.4f} | {ours_common['combined_f1']:.4f} |"
    )

    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_json(payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(JSON_OUT), exist_ok=True)
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Experiment 1 metrics")
    parser.add_argument(
        "--baseline-source",
        default="",
        help="Optional path to E2E/baseline metrics or raw results JSON",
    )
    args = parser.parse_args()

    baseline1, baseline1_source = load_baseline1_metrics(args.baseline_source or None)
    ours = load_ours_metrics()
    rows = build_rows(baseline1, ours)

    baseline1_all = compute_macro(rows, "baseline1", only_common=False)
    ours_all = compute_macro(rows, "ours", only_common=False)
    baseline1_common = compute_macro(rows, "baseline1", only_common=True)
    ours_common = compute_macro(rows, "ours", only_common=True)

    write_csv(rows)
    write_markdown(rows, baseline1_all, ours_all, baseline1_common, ours_common, baseline1_source)
    write_json({
        "baseline1_source": baseline1_source,
        "rows": rows,
        "macro": {
            "baseline1_all": baseline1_all,
            "ours_all": ours_all,
            "baseline1_common": baseline1_common,
            "ours_common": ours_common,
        },
    })

    print("Saved:")
    print(f"  CSV: {CSV_OUT}")
    print(f"  Markdown: {MD_OUT}")
    print(f"  JSON: {JSON_OUT}")
    print(f"  Baseline source: {baseline1_source}")
    print("")
    print("Macro summary:")
    print(f"  E2E all      : Combined={baseline1_all['combined_f1']:.4f} ({baseline1_all['protocol_count']} protocols)")
    print(f"  Ours all     : Combined={ours_all['combined_f1']:.4f} ({ours_all['protocol_count']} protocols)")
    print(f"  E2E common   : Combined={baseline1_common['combined_f1']:.4f} ({baseline1_common['protocol_count']} protocols)")
    print(f"  Ours common  : Combined={ours_common['combined_f1']:.4f} ({ours_common['protocol_count']} protocols)")


if __name__ == "__main__":
    main()
