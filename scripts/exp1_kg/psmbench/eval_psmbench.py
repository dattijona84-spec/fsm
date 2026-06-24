"""
Evaluate PSMBench reproduction results against ground truth.

Usage:
    python eval_psmbench.py BGP
    python eval_psmbench.py TCP BGP DCCP          # multiple
    python eval_psmbench.py --all                 # all 14 protocols
"""

import json, os, sys, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)

from config import RESULTS_DIR, load_protocol_data, PROTOCOLS
from eval_triple_f1 import evaluate_single

OUT_DIR = os.path.join(RESULTS_DIR, "psmbench_repro")


def eval_one(proto, model="deepseek-v4-flash"):
    path = os.path.join(OUT_DIR, proto, f"{proto}_{model}_output.json")
    if not os.path.exists(path):
        print(f"{proto}: NOT FOUND ({path})")
        return None

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    fsm = data.get("final_fsm") or {}
    if isinstance(fsm, str):
        print(f"{proto}: RAW STRING (merge parse failed)")
        return None
    if not fsm.get("states"):
        print(f"{proto}: NO FSM")
        return None

    gt = load_protocol_data(proto)["ground_truth"]
    m = evaluate_single(fsm, gt)
    print(f"{proto:6s}  State-F1={m['states']['f1']:.4f}  "
          f"Trans-F1={m['transitions']['f1']:.4f}  "
          f"Combined={m['combined_f1']:.4f}  "
          f"({len(fsm['states'])}/{len(gt['states'])}s, "
          f"{len(fsm['transitions'])}/{len(gt['transitions'])}t)")
    return m


def main():
    parser = argparse.ArgumentParser(description="Evaluate PSMBench reproduction results")
    parser.add_argument("protocols", nargs="*", default=["TCP"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model", default="deepseek-v4-flash")
    args = parser.parse_args()

    targets = PROTOCOLS if args.all else [p.upper() for p in args.protocols]

    results = {}
    for proto in targets:
        m = eval_one(proto, args.model)
        if m:
            results[proto] = m

    if len(results) >= 2:
        sf1 = sum(r["states"]["f1"] for r in results.values()) / len(results)
        tf1 = sum(r["transitions"]["f1"] for r in results.values()) / len(results)
        comb = (sf1 + tf1) / 2
        print(f"\nMacro-avg ({len(results)} protocols): "
              f"State={sf1:.4f}  Trans={tf1:.4f}  Combined={comb:.4f}")


if __name__ == "__main__":
    main()
