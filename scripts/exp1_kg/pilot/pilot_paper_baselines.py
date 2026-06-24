"""
Pilot comparison for external paper-style PSM extraction baselines on PSMBench.

Runs and/or evaluates:
  - Original PSMBench two-stage method
  - PROSPER-style same-model reimplementation
  - Historical Baseline 2 (TF-IDF RAG) as a reference, if available

Default pilot protocols: TCP, BGP, SIP

Usage examples:
    python pilot_paper_baselines.py --run
    python pilot_paper_baselines.py --eval-only
    python pilot_paper_baselines.py --run --protocols TCP,BGP,SIP --model deepseek-v4-flash
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
PSMBENCH_DIR = os.path.join(HERE, "..", "psmbench")
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, PSMBENCH_DIR)

from config import FAST_MODEL, LLM_MODEL, RESULTS_DIR, load_protocol_data
from eval_triple_f1 import evaluate_single
from psmbench_original_adapted import process_protocol
from exp1_simplified.baseline_prosper import run_prosper


DEFAULT_PROTOCOLS = ["TCP", "BGP", "SIP"]
DEFAULT_METHODS = ["psmbench_original", "prosper"]
PILOT_ROOT = os.path.join(RESULTS_DIR, "paper_baseline_pilot")
DOCS_DIR = os.path.join(RESULTS_DIR, "docs")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
HISTORICAL_B2_CANDIDATES = [
    os.path.join(RESULTS_DIR, "baseline2_rag_extract.json"),
    os.path.join(RESULTS_DIR, "baseline_outputs", "baseline2_rag_extract.json"),
]
HISTORICAL_PSMBENCH_ROOT = os.path.join(RESULTS_DIR, "psmbench_repro")
HISTORICAL_PROSPER_ROOT = os.path.join(RESULTS_DIR, "prosper_repro")

DEFAULT_MODEL = FAST_MODEL or LLM_MODEL or "deepseek-v4-flash"


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "default"


def parse_csv_list(text: str | None, default: list[str]) -> list[str]:
    if not text:
        return list(default)
    return [item.strip().upper() for item in text.split(",") if item.strip()]


def method_out_root(method_name: str, model_name: str) -> str:
    return os.path.join(PILOT_ROOT, method_name, slugify(model_name))


def run_psmbench_original(protocols: list[str], model_name: str) -> None:
    out_root = method_out_root("psmbench_original", model_name)
    os.makedirs(out_root, exist_ok=True)
    for proto in protocols:
        process_protocol(proto, model_name, verbose=True, out_root=out_root)


def run_prosper_method(protocols: list[str], model_name: str) -> None:
    out_root = method_out_root("prosper", model_name)
    os.makedirs(out_root, exist_ok=True)
    for proto in protocols:
        run_prosper(proto, model_name=model_name, out_dir=out_root)


def load_psmbench_original_output(proto: str, model_name: str) -> tuple[dict[str, Any] | None, bool]:
    out_root = method_out_root("psmbench_original", model_name)
    path = os.path.join(out_root, proto, f"{proto}_{model_name}_output.json")
    if not os.path.exists(path):
        historical_path = os.path.join(HISTORICAL_PSMBENCH_ROOT, proto, f"{proto}_{model_name}_output.json")
        if os.path.exists(historical_path):
            path = historical_path
        else:
            return None, False

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    fsm = payload.get("final_fsm")
    if isinstance(fsm, dict):
        return fsm, True
    return None, False


def load_prosper_output(proto: str, model_name: str) -> tuple[dict[str, Any] | None, bool]:
    out_root = method_out_root("prosper", model_name)
    bundle_path = os.path.join(out_root, f"prosper_{proto}_bundle.json")
    merged_path = os.path.join(out_root, f"prosper_{proto}_merged.json")
    historical_bundle_path = os.path.join(HISTORICAL_PROSPER_ROOT, f"prosper_{proto}_bundle.json")
    historical_merged_path = os.path.join(HISTORICAL_PROSPER_ROOT, f"prosper_{proto}_merged.json")

    if os.path.exists(bundle_path):
        with open(bundle_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        fsm = payload.get("final_fsm")
        if isinstance(fsm, dict):
            return fsm, True

    if os.path.exists(merged_path):
        with open(merged_path, "r", encoding="utf-8") as f:
            fsm = json.load(f)
        if isinstance(fsm, dict):
            return fsm, True

    if os.path.exists(historical_bundle_path):
        with open(historical_bundle_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        fsm = payload.get("final_fsm")
        if isinstance(fsm, dict):
            return fsm, True

    if os.path.exists(historical_merged_path):
        with open(historical_merged_path, "r", encoding="utf-8") as f:
            fsm = json.load(f)
        if isinstance(fsm, dict):
            return fsm, True

    return None, False


def load_historical_baseline2(proto: str) -> tuple[dict[str, Any] | None, bool]:
    path = next((p for p in HISTORICAL_B2_CANDIDATES if os.path.exists(p)), None)
    if not path:
        return None, False
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    extracted = payload.get(proto, {}).get("extracted")
    if isinstance(extracted, dict):
        return extracted, True
    return None, False


def evaluate_method(
    method_name: str,
    protocols: list[str],
    model_name: str,
) -> dict[str, Any]:
    loader_map = {
        "psmbench_original": load_psmbench_original_output,
        "prosper": load_prosper_output,
        "baseline2_historical": lambda proto, _: load_historical_baseline2(proto),
    }
    display_map = {
        "psmbench_original": "PSMBench Original (Same-Model)",
        "prosper": "PROSPER-style (Same-Model)",
        "baseline2_historical": "Baseline 2 (Historical)",
    }
    loader = loader_map[method_name]

    per_protocol: list[dict[str, Any]] = []
    state_f1s: list[float] = []
    trans_f1s: list[float] = []
    combined_f1s: list[float] = []
    parse_failures = 0
    nonzero_trans_protocols = 0

    for proto in protocols:
        fsm, parse_success = loader(proto, model_name)
        gt = load_protocol_data(proto)["ground_truth"]

        row: dict[str, Any] = {
            "protocol": proto,
            "parse_success": parse_success,
            "state_count": len(fsm.get("states", [])) if isinstance(fsm, dict) else 0,
            "transition_count": len(fsm.get("transitions", [])) if isinstance(fsm, dict) else 0,
            "state_f1": None,
            "trans_f1": None,
            "combined_f1": None,
        }

        if not parse_success or not isinstance(fsm, dict):
            parse_failures += 1
            per_protocol.append(row)
            continue

        metrics = evaluate_single(fsm, gt)
        row.update({
            "state_f1": metrics["states"]["f1"],
            "trans_f1": metrics["transitions"]["f1"],
            "combined_f1": metrics["combined_f1"],
        })
        per_protocol.append(row)

        state_f1s.append(metrics["states"]["f1"])
        trans_f1s.append(metrics["transitions"]["f1"])
        combined_f1s.append(metrics["combined_f1"])
        if metrics["transitions"]["f1"] > 0:
            nonzero_trans_protocols += 1

    def avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "method_key": method_name,
        "method_name": display_map[method_name],
        "model": model_name,
        "protocols": protocols,
        "paper_positioning": {
            "role": (
                "external paper baseline under unified same-model setting"
                if method_name == "prosper" else
                "historical internal baseline reference"
                if method_name == "baseline2_historical" else
                "reference benchmark method under unified same-model setting"
            ),
        },
        "per_protocol": per_protocol,
        "macro": {
            "state_f1": avg(state_f1s),
            "trans_f1": avg(trans_f1s),
            "combined_f1": avg(combined_f1s),
            "parsed_protocols": len(state_f1s),
            "parse_failures": parse_failures,
            "nonzero_transition_protocols": nonzero_trans_protocols,
        },
    }


def rank_methods(summaries: list[dict[str, Any]], total_protocols: int) -> list[dict[str, Any]]:
    def sort_key(summary: dict[str, Any]) -> tuple:
        macro = summary["macro"]
        return (
            1 if macro["parsed_protocols"] == total_protocols else 0,
            macro["combined_f1"],
            macro["trans_f1"],
            macro["nonzero_transition_protocols"],
            -macro["parse_failures"],
        )

    return sorted(summaries, key=sort_key, reverse=True)


def build_selection_verdict(
    method_summaries: list[dict[str, Any]],
    total_protocols: int,
) -> dict[str, Any]:
    by_key = {summary["method_key"]: summary for summary in method_summaries}
    prosper = by_key.get("prosper")
    baseline2 = by_key.get("baseline2_historical")

    if not prosper:
        return {
            "method": "prosper",
            "verdict": "not_evaluated",
            "worth_main_table": False,
            "criteria": {},
            "notes": ["PROSPER summary not present."],
        }

    macro = prosper["macro"]
    criteria = {
        "all_protocols_parsed": macro["parsed_protocols"] == total_protocols,
        "nonzero_transitions_at_least_2": macro["nonzero_transition_protocols"] >= 2,
        "combined_f1_beats_baseline2": None,
        "parse_failures_acceptable": macro["parse_failures"] <= 1,
    }
    if baseline2:
        criteria["combined_f1_beats_baseline2"] = (
            macro["combined_f1"] > baseline2["macro"]["combined_f1"]
        )

    worth_main_table = (
        criteria["all_protocols_parsed"]
        and criteria["nonzero_transitions_at_least_2"]
        and criteria["parse_failures_acceptable"]
        and criteria["combined_f1_beats_baseline2"] is not False
    )

    notes: list[str] = []
    if worth_main_table:
        notes.append(
            "Keep as an external paper baseline under a unified same-model setting."
        )
    else:
        notes.append(
            "Do not force into the main table yet; keep as a pilot or failure-analysis baseline."
        )
    if baseline2:
        relation = "above" if criteria["combined_f1_beats_baseline2"] else "not above"
        notes.append(
            f"Compared with historical Baseline 2, PROSPER-style is {relation} the pilot Combined F1 threshold."
        )
    if not criteria["nonzero_transitions_at_least_2"]:
        notes.append(
            "Transition recovery remains too weak to support a convincing external-baseline role."
        )

    return {
        "method": "prosper",
        "verdict": "keep" if worth_main_table else "hold",
        "worth_main_table": worth_main_table,
        "criteria": criteria,
        "notes": notes,
    }


def write_outputs(
    protocols: list[str],
    model_name: str,
    method_summaries: list[dict[str, Any]],
) -> tuple[str, str, str]:
    os.makedirs(PILOT_ROOT, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    proto_slug = "-".join(p.lower() for p in protocols)
    model_slug = slugify(model_name)
    base_name = f"paper_baseline_pilot_{proto_slug}_{model_slug}"

    json_path = os.path.join(METRICS_DIR, f"{base_name}.json")
    csv_path = os.path.join(METRICS_DIR, f"{base_name}.csv")
    md_path = os.path.join(DOCS_DIR, f"{base_name}.md")

    ranking = rank_methods(method_summaries, len(protocols))
    selection = build_selection_verdict(method_summaries, len(protocols))
    payload = {
        "protocols": protocols,
        "model": model_name,
        "ranking": [s["method_key"] for s in ranking],
        "selection": selection,
        "methods": method_summaries,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    csv_rows: list[dict[str, Any]] = []
    for summary in method_summaries:
        for row in summary["per_protocol"]:
            csv_rows.append({
                "method": summary["method_name"],
                "protocol": row["protocol"],
                "parse_success": row["parse_success"],
                "state_count": row["state_count"],
                "transition_count": row["transition_count"],
                "state_f1": row["state_f1"],
                "trans_f1": row["trans_f1"],
                "combined_f1": row["combined_f1"],
            })

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method", "protocol", "parse_success",
                "state_count", "transition_count",
                "state_f1", "trans_f1", "combined_f1",
            ],
        )
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    lines: list[str] = []
    lines.append("# Paper Baseline Pilot Summary")
    lines.append("")
    lines.append(f"- Protocols: `{', '.join(protocols)}`")
    lines.append(f"- Model: `{model_name}`")
    lines.append("")
    lines.append("## Positioning")
    lines.append("")
    lines.append(
        "- `PROSPER-style (Same-Model)` is treated as an external paper baseline under a unified same-model setting."
    )
    lines.append(
        "- This pilot does not claim to reproduce the original HotNets 2023 model setup or reported numbers."
    )
    lines.append("")
    lines.append("## Ranking")
    lines.append("")
    for idx, summary in enumerate(ranking, start=1):
        macro = summary["macro"]
        lines.append(
            f"{idx}. `{summary['method_name']}` — Combined={macro['combined_f1']:.4f}, "
            f"Trans-F1={macro['trans_f1']:.4f}, "
            f"Nonzero-Trans-Protocols={macro['nonzero_transition_protocols']}, "
            f"Parse-Failures={macro['parse_failures']}"
        )

    lines.append("")
    lines.append("## Selection Verdict")
    lines.append("")
    lines.append(
        f"- Verdict: `{selection['verdict']}`"
    )
    lines.append(
        f"- Worth keeping for main table: `{selection['worth_main_table']}`"
    )
    lines.append("- Criteria:")
    for key, value in selection["criteria"].items():
        lines.append(f"  - `{key}` = `{value}`")
    lines.append("- Notes:")
    for note in selection["notes"]:
        lines.append(f"  - {note}")
    lines.append("")
    lines.append("## Macro Comparison")
    lines.append("")
    lines.append("| Method | Parsed | Parse Failures | Nonzero Trans Protocols | State-F1 | Trans-F1 | Combined F1 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for summary in method_summaries:
        macro = summary["macro"]
        lines.append(
            f"| {summary['method_name']} | {macro['parsed_protocols']} | "
            f"{macro['parse_failures']} | {macro['nonzero_transition_protocols']} | "
            f"{macro['state_f1']:.4f} | {macro['trans_f1']:.4f} | {macro['combined_f1']:.4f} |"
        )

    lines.append("")
    lines.append("## Per-Protocol Comparison")
    lines.append("")
    lines.append("| Method | Protocol | Parse Success | States | Transitions | State-F1 | Trans-F1 | Combined F1 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for summary in method_summaries:
        for row in summary["per_protocol"]:
            sf1 = "-" if row["state_f1"] is None else f"{row['state_f1']:.4f}"
            tf1 = "-" if row["trans_f1"] is None else f"{row['trans_f1']:.4f}"
            cf1 = "-" if row["combined_f1"] is None else f"{row['combined_f1']:.4f}"
            lines.append(
                f"| {summary['method_name']} | {row['protocol']} | "
                f"{'Yes' if row['parse_success'] else 'No'} | {row['state_count']} | "
                f"{row['transition_count']} | {sf1} | {tf1} | {cf1} |"
            )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot comparison for paper baselines on PSMBench")
    parser.add_argument("--run", action="store_true", help="Run the candidate methods before evaluation")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate existing outputs")
    parser.add_argument("--protocols", default="TCP,BGP,SIP", help="Comma-separated protocol list")
    parser.add_argument("--methods", default="psmbench_original,prosper", help="Comma-separated method list")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Shared model name for fair comparison")
    args = parser.parse_args()

    protocols = parse_csv_list(args.protocols, DEFAULT_PROTOCOLS)
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    if not args.run and not args.eval_only:
        parser.error("Choose one of --run or --eval-only.")

    if args.run:
        if "psmbench_original" in methods:
            print("\n=== Running PSMBench Original ===")
            run_psmbench_original(protocols, args.model)
        if "prosper" in methods:
            print("\n=== Running PROSPER ===")
            run_prosper_method(protocols, args.model)

    method_summaries: list[dict[str, Any]] = []
    for method_name in methods:
        method_summaries.append(evaluate_method(method_name, protocols, args.model))

    if any(os.path.exists(path) for path in HISTORICAL_B2_CANDIDATES):
        method_summaries.append(evaluate_method("baseline2_historical", protocols, args.model))

    json_path, csv_path, md_path = write_outputs(protocols, args.model, method_summaries)

    print("\n=== Pilot Summary ===")
    for summary in rank_methods(method_summaries, len(protocols)):
        macro = summary["macro"]
        print(
            f"{summary['method_name']}: Combined={macro['combined_f1']:.4f}, "
            f"Trans-F1={macro['trans_f1']:.4f}, Parsed={macro['parsed_protocols']}, "
            f"Nonzero-Trans={macro['nonzero_transition_protocols']}, "
            f"Parse-Failures={macro['parse_failures']}"
        )

    print("\nSaved:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")
    print(f"  MD:   {md_path}")


if __name__ == "__main__":
    main()
