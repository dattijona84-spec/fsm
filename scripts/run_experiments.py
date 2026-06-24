"""
Experiment Runner — orchestrates all baselines and evaluation.

Usage:
  python run_experiments.py --exp1              # Run Experiment 1 only
  python run_experiments.py --exp2              # Run Experiment 2 only
  python run_experiments.py --all               # Run both experiments
  python run_experiments.py --eval-only         # Only re-run evaluation
  python run_experiments.py --protocol TCP,BGP  # Run specific protocols
  python run_experiments.py --paper-baseline-pilot --protocols TCP,BGP,SIP

Before running:
  1. Set OPENAI_API_KEY environment variable (or edit config.py)
  2. Optionally set OPENAI_BASE_URL and LLM_MODEL
  3. pip install openai sentence-transformers numpy
"""

import os
import sys
import json
import argparse

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_exp1_baselines(protocols=None):
    """Run Experiment 1: Knowledge Graph Construction baselines."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Knowledge Graph Construction")
    print("="*70)

    from exp1_kg.config import PROTOCOLS
    protocols = protocols or PROTOCOLS

    # Baseline 1: End-to-End LLM
    print("\n--- Baseline 1: End-to-End LLM Generic Extraction ---")
    from exp1_kg import baseline1_e2e_llm
    # Note: this runs all protocols; for subset support, edit the module's main()
    baseline1_e2e_llm.main()

    # Baseline 2: RAG Direct Extraction
    print("\n--- Baseline 2: RAG Direct Extraction ---")
    from exp1_kg import baseline2_rag_extract
    baseline2_rag_extract.main()

    # Evaluate both baselines
    print("\n--- Evaluating Baseline 1 ---")
    from exp1_kg.eval_triple_f1 import evaluate_results_file
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results", "exp1")
    b1_path = os.path.join(results_dir, "baseline1_e2e_llm.json")
    if os.path.exists(b1_path):
        summary1 = evaluate_results_file(b1_path)
        print(f"  Baseline 1 Macro Combined F1: {summary1['macro_avg_combined_f1']:.4f}")

    print("\n--- Evaluating Baseline 2 ---")
    b2_path = os.path.join(results_dir, "baseline2_rag_extract.json")
    if os.path.exists(b2_path):
        summary2 = evaluate_results_file(b2_path)
        print(f"  Baseline 2 Macro Combined F1: {summary2['macro_avg_combined_f1']:.4f}")


def run_exp2_baselines(protocols=None):
    """Run Experiment 2: Test Case Generation baselines."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Test Case Generation")
    print("="*70)

    # Baseline 1: End-to-End LLM Direct
    print("\n--- Baseline 1: End-to-End LLM Direct Generation ---")
    from exp2_tc import baseline1_e2e_llm
    baseline1_e2e_llm.main()

    # Baseline 2: Retrieval + CoT
    print("\n--- Baseline 2: Full-Text Retrieval + CoT ---")
    from exp2_tc import baseline2_retrieval_cot
    baseline2_retrieval_cot.main()

    # Evaluate
    print("\n--- Evaluating Baseline 1 ---")
    from exp2_tc.eval_metrics import evaluate_results_file
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results", "exp2")
    b1_path = os.path.join(results_dir, "exp2_baseline1_e2e_llm.json")
    if os.path.exists(b1_path):
        summary1 = evaluate_results_file(b1_path)
        m = summary1['macro_averages']
        print(f"  HPC={m['macro_avg_HPC']:.4f}  CVR={m['macro_avg_CVR']:.4f}  Coverage={m['macro_avg_coverage']:.4f}")

    print("\n--- Evaluating Baseline 2 ---")
    b2_path = os.path.join(results_dir, "exp2_baseline2_retrieval_cot.json")
    if os.path.exists(b2_path):
        summary2 = evaluate_results_file(b2_path)
        m = summary2['macro_averages']
        print(f"  HPC={m['macro_avg_HPC']:.4f}  CVR={m['macro_avg_CVR']:.4f}  Coverage={m['macro_avg_coverage']:.4f}")


def eval_only():
    """Re-run evaluation on existing results without calling LLMs."""
    print("\n" + "="*70)
    print("EVALUATION ONLY (no LLM calls)")
    print("="*70)

    from exp1_kg.eval_triple_f1 import evaluate_results_file as eval1
    from exp2_tc.eval_metrics import evaluate_results_file as eval2

    # Exp1
    results_dir1 = os.path.join(os.path.dirname(__file__), "..", "results", "exp1")
    for fname in ["baseline1_e2e_llm.json", "baseline2_rag_extract.json"]:
        path = os.path.join(results_dir1, fname)
        if os.path.exists(path):
            print(f"\n[Exp1] Evaluating {fname}...")
            eval1(path)

    # Exp2
    results_dir2 = os.path.join(os.path.dirname(__file__), "..", "results", "exp2")
    for fname in ["exp2_baseline1_e2e_llm.json", "exp2_baseline2_retrieval_cot.json"]:
        path = os.path.join(results_dir2, fname)
        if os.path.exists(path):
            print(f"\n[Exp2] Evaluating {fname}...")
            eval2(path)


def print_summary():
    """Print a summary table of all available results."""
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)

    # Experiment 1
    results_dir1 = os.path.join(os.path.dirname(__file__), "..", "results", "exp1")
    print("\nExperiment 1 — Knowledge Graph Construction:")
    print(f"{'Baseline':<30} {'State-F1':>10} {'Trans-F1':>10} {'Combined':>10}")
    print("-"*60)
    for fname in ["baseline1_e2e_llm_metrics.json", "baseline2_rag_extract_metrics.json"]:
        path = os.path.join(results_dir1, fname)
        if os.path.exists(path):
            with open(path, "r") as f:
                s = json.load(f)
            label = fname.replace("_metrics.json", "")
            print(f"{label:<30} {s['macro_avg_state_f1']:>10.4f} {s['macro_avg_transition_f1']:>10.4f} {s['macro_avg_combined_f1']:>10.4f}")

    # Experiment 2
    results_dir2 = os.path.join(os.path.dirname(__file__), "..", "results", "exp2")
    print("\nExperiment 2 — Test Case Generation:")
    print(f"{'Baseline':<30} {'HPC':>10} {'CVR':>10} {'Coverage':>10}")
    print("-"*60)
    for fname in ["exp2_baseline1_e2e_llm_metrics.json", "exp2_baseline2_retrieval_cot_metrics.json"]:
        path = os.path.join(results_dir2, fname)
        if os.path.exists(path):
            with open(path, "r") as f:
                s = json.load(f)
            m = s['macro_averages']
            label = fname.replace("_metrics.json", "")
            print(f"{label:<30} {m['macro_avg_HPC']:>10.4f} {m['macro_avg_CVR']:>10.4f} {m['macro_avg_coverage']:>10.4f}")


def run_paper_baseline_pilot(protocols=None, model_name=None, run_methods=False):
    """Run or evaluate paper-style baseline pilot comparison."""
    print("\n" + "="*70)
    print("PAPER-STYLE BASELINE PILOT")
    print("="*70)

    from exp1_kg.config import FAST_MODEL
    from exp1_kg.pilot import pilot_paper_baselines

    protocol_csv = ",".join(protocols or ["TCP", "BGP", "SIP"])
    argv = [
        "pilot_paper_baselines.py",
        "--protocols", protocol_csv,
        "--model", model_name or FAST_MODEL or "deepseek-v4-flash",
    ]
    argv.append("--run" if run_methods else "--eval-only")

    old_argv = sys.argv[:]
    try:
        sys.argv = argv
        pilot_paper_baselines.main()
    finally:
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description="Run PSMBench-based experiments")
    parser.add_argument("--exp1", action="store_true", help="Run Experiment 1")
    parser.add_argument("--exp2", action="store_true", help="Run Experiment 2")
    parser.add_argument("--all", action="store_true", help="Run both experiments")
    parser.add_argument("--eval-only", action="store_true", help="Re-run evaluation only")
    parser.add_argument("--summary", action="store_true", help="Print summary table")
    parser.add_argument("--paper-baseline-pilot", action="store_true",
                        help="Run/evaluate the paper-style baseline pilot (PSMBench original + PROSPER)")
    parser.add_argument("--model", type=str, default=None,
                        help="Optional shared model name for paper baseline pilot")
    parser.add_argument("--protocols", type=str, default=None,
                        help="Comma-separated list of protocols (default: all 14)")

    args = parser.parse_args()

    protocols = None
    if args.protocols:
        protocols = [p.strip() for p in args.protocols.split(",")]

    if args.summary:
        print_summary()
        return

    if args.paper_baseline_pilot:
        run_paper_baseline_pilot(
            protocols,
            model_name=args.model,
            run_methods=not args.eval_only,
        )
        return

    if args.eval_only:
        eval_only()
        print_summary()
        return

    if args.all or args.exp1:
        run_exp1_baselines(protocols)

    if args.all or args.exp2:
        run_exp2_baselines(protocols)

    if not (args.exp1 or args.exp2):
        parser.print_help()
        print("\nExample: python run_experiments.py --exp1 --protocols TCP,BGP,DHCP")

    print_summary()


if __name__ == "__main__":
    main()
