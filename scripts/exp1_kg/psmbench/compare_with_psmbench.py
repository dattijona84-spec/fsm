"""
Compare our method results against PSMBench baselines.

Usage:
    python compare_with_psmbench.py              # Show all protocols, DS-V3
    python compare_with_psmbench.py --model DS-R1  # Compare against DS-R1
    python compare_with_psmbench.py --proto TCP     # Single protocol detail
"""

import json
import os
import sys
import argparse
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASELINE_PATH = os.path.join(BASE_DIR, "..", "..", "..", "datasets", "psmbench", "psmbench_baselines.json")
OUR_RESULTS_PATH = os.path.join(BASE_DIR, "..", "..", "..", "results", "exp1", "our_method_metrics_charngram.json")


def load_baselines() -> dict:
    with open(BASELINE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_our_results() -> dict:
    """Load our latest evaluation results."""
    if os.path.exists(OUR_RESULTS_PATH):
        with open(OUR_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def fmt_f1(val, ref=None):
    """Format F1 value with comparison marker."""
    if val is None:
        return "  —  "
    s = f"{val:.3f}"
    if ref is not None and val > ref:
        s += " +"
    return s


def compare_all(our: dict, baseline_model: str = "DS-V3"):
    """Print full comparison table for all 14 protocols."""
    bl = load_baselines()
    if baseline_model not in bl:
        print(f"Model {baseline_model} not found. Available: {list(bl.keys())}")
        return

    bm = bl[baseline_model]
    bproto = bm["protocols"]

    print(f"\n{'='*95}")
    print(f"  Our Method vs PSMBench {baseline_model} — Per-Protocol Comparison")
    print(f"  [!] PSMBench uses SBERT, Our Method uses Char N-Gram TF-IDF (not directly comparable)")
    print(f"{'='*95}")
    print(f"  {'Protocol':<7} {'PSMB State-F1':<15} {'Our State-F1':<13} {'PSMB Trans-F1':<15} {'Our Trans-F1':<13} {'PSMB Comb':<11} {'Our Comb':<10}")
    print(f"  {'-'*7} {'-'*15} {'-'*13} {'-'*15} {'-'*13} {'-'*11} {'-'*10}")

    for proto in sorted(bproto.keys()):
        bp = bproto[proto]
        op = our.get("protocols", {}).get(proto, {}) if "protocols" in our else {}

        ps_state = bp.get("state_f1")
        ps_trans = bp.get("partial_trans_f1")  # PSMBench uses partial for comparison
        ps_comb = (ps_state + ps_trans) / 2 if ps_state is not None and ps_trans is not None else None

        our_state = op.get("state_f1") if op else None
        our_trans = op.get("trans_f1") if op else None
        our_comb = op.get("combined_f1") if op else None

        print(f"  {proto:<7} {fmt_f1(ps_state):<15} {fmt_f1(our_state):<13} {fmt_f1(ps_trans):<15} {fmt_f1(our_trans):<13} {fmt_f1(ps_comb):<11} {fmt_f1(our_comb):<10}")

    # Macro averages
    bm_macro = bm.get("macro_avg", {})
    ps_state_m = bm_macro.get("state_f1")
    ps_trans_m = bm_macro.get("partial_trans_f1")
    ps_comb_m = (ps_state_m + ps_trans_m) / 2 if ps_state_m and ps_trans_m else None

    our_macro = our.get("macro_avg", {})
    our_state_m = our_macro.get("state_f1")
    our_trans_m = our_macro.get("trans_f1")
    our_comb_m = our_macro.get("combined_f1")

    print(f"  {'-'*7} {'-'*15} {'-'*13} {'-'*15} {'-'*13} {'-'*11} {'-'*10}")
    print(f"  {'MACRO':<7} {fmt_f1(ps_state_m):<15} {fmt_f1(our_state_m):<13} {fmt_f1(ps_trans_m):<15} {fmt_f1(our_trans_m):<13} {fmt_f1(ps_comb_m):<11} {fmt_f1(our_comb_m):<10}")
    print(f"\n  ✓ = Our method exceeds PSMBench {baseline_model} on this metric (same evaluation function assumed)")


def compare_single(proto: str, our: dict):
    """Print detailed comparison for a single protocol."""
    bl = load_baselines()
    proto = proto.upper()

    print(f"\n{'='*80}")
    print(f"  {proto} — Detailed Comparison (PSMBench vs Our Method)")
    print(f"{'='*80}")

    # PSMBench data
    print(f"\n  {'Model':<15} {'State-F1':<10} {'Trans-F1':<12} {'Trans P':<10} {'Trans R':<10} {'Combined':<10}")
    print(f"  {'-'*15} {'-'*10} {'-'*12} {'-'*10} {'-'*10} {'-'*10}")
    for model_name in ["DS-V3", "DS-R1"]:
        if model_name in bl:
            bp = bl[model_name]["protocols"].get(proto, {})
            if bp:
                sf1 = bp.get("state_f1", 0)
                tf1 = bp.get("partial_trans_f1", 0)
                tp = bp.get("extracted_trans", 0)
                tr = bp.get("gt_trans", 0)
                tm = bp.get("matched_trans", 0)
                prec = tm/tp if tp else 0
                rec = tm/tr if tr else 0
                comb = (sf1 + tf1) / 2
                print(f"  PSMB {model_name:<10} {sf1:<10.3f} {tf1:<12.3f} {prec:<10.3f} {rec:<10.3f} {comb:<10.3f}")

    # Our data
    op = our.get("protocols", {}).get(proto, {}) if "protocols" in our else {}
    if op:
        sf1 = op.get("state_f1", 0)
        tf1 = op.get("trans_f1", 0)
        comb = op.get("combined_f1", 0)
        print(f"  {'OUR':<15} {sf1:<10.3f} {tf1:<12.3f} {'—':<10} {'—':<10} {comb:<10.3f}")

    print(f"\n  [!] PSMBench uses SBERT; Our Method uses Char N-Gram TF-IDF.")


def main():
    parser = argparse.ArgumentParser(description="Compare our results with PSMBench baselines")
    parser.add_argument("--model", default="DS-V3", help="PSMBench model to compare against (DS-V3, DS-R1)")
    parser.add_argument("--proto", help="Single protocol detail view")
    parser.add_argument("--our-results", help="Path to our results JSON (default: our_method_metrics_charngram.json)")
    args = parser.parse_args()

    our = load_our_results()

    if not our:
        # Fallback: load individual protocol results
        print("No aggregate results file found. Use --our-results to specify path.")
        print("Showing PSMBench baselines only:")
        our = {}

    if args.proto:
        compare_single(args.proto, our)
    else:
        compare_all(our, args.model)


if __name__ == "__main__":
    main()
