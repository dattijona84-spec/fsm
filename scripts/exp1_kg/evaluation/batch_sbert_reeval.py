"""
Batch re-evaluate all experiments using char n-gram TF-IDF (upgraded fallback).

Reads existing raw LLM outputs (baseline JSONs, step3_fused JSONs, ablation JSONs)
and re-computes Triple F1 metrics using the improved char-wb TF-IDF vectorizer.

Usage:
    python exp1_kg/batch_sbert_reeval.py
    python exp1_kg/batch_sbert_reeval.py --protocol TCP
"""

import json
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import PROTOCOLS, RESULTS_DIR, load_protocol_data
from eval_triple_f1 import evaluate_single, compute_metrics
import numpy as np

OUT_DIR = RESULTS_DIR


def _reeval_baseline(results_path, name):
    """Re-evaluate a baseline results file (format: {proto: {extracted, ground_truth}})."""
    print(f"\n{'='*60}")
    print(f"Re-evaluating: {name}")
    print(f"{'='*60}")

    with open(results_path, 'r', encoding='utf-8') as f:
        all_results = json.load(f)

    per_proto = {}
    state_f1s, trans_f1s, combineds = [], [], []

    for proto in PROTOCOLS:
        if proto not in all_results:
            continue
        data = all_results[proto]
        extracted = data.get('extracted', {})
        gt = data.get('ground_truth', {})

        if 'error' in extracted or not extracted.get('states') and not extracted.get('transitions'):
            print(f"  {proto}: SKIPPED ({extracted.get('error', 'no data')})")
            continue

        metrics = evaluate_single(extracted, gt)
        per_proto[proto] = metrics
        state_f1s.append(metrics['states']['f1'])
        trans_f1s.append(metrics['transitions']['f1'])
        combineds.append(metrics['combined_f1'])
        print(f"  {proto}: S-F1={metrics['states']['f1']:.4f}  T-F1={metrics['transitions']['f1']:.4f}  Comb={metrics['combined_f1']:.4f}")

    macro_state = round(np.mean(state_f1s), 4) if state_f1s else 0.0
    macro_trans = round(np.mean(trans_f1s), 4) if trans_f1s else 0.0
    macro_comb = round(np.mean(combineds), 4) if combineds else 0.0

    summary = {
        'name': name,
        'macro_state_f1': macro_state,
        'macro_trans_f1': macro_trans,
        'macro_combined_f1': macro_comb,
        'n_protocols': len(per_proto),
        'per_protocol': per_proto,
    }

    out_path = os.path.join(OUT_DIR, f"{name}_metrics_charngram.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n  MACRO: State-F1={macro_state:.4f}  Trans-F1={macro_trans:.4f}  Combined={macro_comb:.4f}")
    print(f"  Saved to: {out_path}")
    return summary


def _reeval_our_method():
    """Re-evaluate Our Method step3_fused results (one file per protocol)."""
    print(f"\n{'='*60}")
    print("Re-evaluating: Our Method (step3_fused)")
    print(f"{'='*60}")

    per_proto = {}
    state_f1s, trans_f1s, combineds = [], [], []

    for proto in PROTOCOLS:
        step3_path = os.path.join(OUT_DIR, f"step3_fused_{proto}.json")
        if not os.path.exists(step3_path):
            print(f"  {proto}: NO FILE")
            continue

        with open(step3_path, 'r', encoding='utf-8') as f:
            fused = json.load(f)

        # step3_fused format: {"protocol": "...", "states": [...], "transitions": [...], ...}
        # or: list of subgraphs with a fused state_machine
        # Handle both formats
        if isinstance(fused, dict) and 'state_machine' in fused:
            extracted = fused['state_machine']
        elif isinstance(fused, dict) and 'states' in fused:
            extracted = fused
        elif isinstance(fused, list):
            # Look for a fused result in the list
            extracted = {'states': [], 'transitions': [], 'initial_state': '', 'final_states': []}
            for item in fused:
                if isinstance(item, dict) and 'state_machine' in item:
                    sm = item['state_machine']
                    extracted['states'].extend(sm.get('states', []))
                    extracted['transitions'].extend(sm.get('transitions', []))
                    if sm.get('initial_state'):
                        extracted['initial_state'] = sm['initial_state']
                    extracted['final_states'].extend(sm.get('final_states', []))
            # Dedup
            extracted['states'] = list(set(extracted['states']))
            extracted['final_states'] = list(set(extracted['final_states']))
        else:
            print(f"  {proto}: UNKNOWN FORMAT")
            continue

        try:
            data = load_protocol_data(proto)
            gt = data['ground_truth']
        except Exception:
            print(f"  {proto}: CANNOT LOAD GT")
            continue

        metrics = evaluate_single(extracted, gt)
        per_proto[proto] = metrics
        state_f1s.append(metrics['states']['f1'])
        trans_f1s.append(metrics['transitions']['f1'])
        combineds.append(metrics['combined_f1'])
        print(f"  {proto}: S-F1={metrics['states']['f1']:.4f}  T-F1={metrics['transitions']['f1']:.4f}  Comb={metrics['combined_f1']:.4f}")

    macro_state = round(np.mean(state_f1s), 4) if state_f1s else 0.0
    macro_trans = round(np.mean(trans_f1s), 4) if trans_f1s else 0.0
    macro_comb = round(np.mean(combineds), 4) if combineds else 0.0

    summary = {
        'name': 'our_method',
        'macro_state_f1': macro_state,
        'macro_trans_f1': macro_trans,
        'macro_combined_f1': macro_comb,
        'n_protocols': len(per_proto),
        'per_protocol': per_proto,
    }

    out_path = os.path.join(OUT_DIR, "our_method_metrics_charngram.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n  MACRO: State-F1={macro_state:.4f}  Trans-F1={macro_trans:.4f}  Combined={macro_comb:.4f}")
    print(f"  Saved to: {out_path}")
    return summary


def _reeval_ablation(ablation_name, step3_filename):
    """Re-evaluate an ablation result."""
    print(f"\n{'='*60}")
    print(f"Re-evaluating: {ablation_name}")
    print(f"{'='*60}")

    step3_path = os.path.join(OUT_DIR, step3_filename)
    if not os.path.exists(step3_path):
        print(f"  FILE NOT FOUND: {step3_path}")
        return None

    with open(step3_path, 'r', encoding='utf-8') as f:
        fused = json.load(f)

    # Extract the state machine
    if isinstance(fused, dict) and 'state_machine' in fused:
        extracted = fused['state_machine']
    elif isinstance(fused, dict) and 'states' in fused:
        extracted = fused
    else:
        extracted = {'states': [], 'transitions': []}

    try:
        data = load_protocol_data('TCP')
        gt = data['ground_truth']
    except Exception:
        print("  CANNOT LOAD GT")
        return None

    metrics = evaluate_single(extracted, gt)
    print(f"  TCP: S-F1={metrics['states']['f1']:.4f}  T-F1={metrics['transitions']['f1']:.4f}  Comb={metrics['combined_f1']:.4f}")

    out_path = os.path.join(OUT_DIR, f"{ablation_name}_metrics_charngram.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=str, default=None)
    args = parser.parse_args()

    all_summaries = {}

    # 1. Baseline 1 (SP-E2E)
    b1_path = os.path.join(OUT_DIR, "baseline1_e2e_llm.json")
    if os.path.exists(b1_path):
        s = _reeval_baseline(b1_path, "baseline1_e2e_llm")
        all_summaries['baseline1'] = s

    # 2. Baseline 2 (RAG)
    b2_path = os.path.join(OUT_DIR, "baseline2_rag_extract.json")
    if os.path.exists(b2_path):
        s = _reeval_baseline(b2_path, "baseline2_rag_extract")
        all_summaries['baseline2'] = s

    # 3. Our Method
    s = _reeval_our_method()
    all_summaries['our_method'] = s

    # 4. Ablations
    _reeval_ablation("ablation1", "step3_fused_ablation1_TCP.json")
    _reeval_ablation("ablation2", "step3_fused_ablation2_TCP.json")

    # Print summary comparison table
    print(f"\n{'='*70}")
    print("SUMMARY: Char N-Gram TF-IDF Re-evaluation Results")
    print(f"{'='*70}")
    print(f"{'Method':<25} {'State-F1':>10} {'Trans-F1':>10} {'Combined':>10} {'N':>6}")
    print("-" * 65)
    for name, s in all_summaries.items():
        if s:
            print(f"{name:<25} {s['macro_state_f1']:>10.4f} {s['macro_trans_f1']:>10.4f} {s['macro_combined_f1']:>10.4f} {s.get('n_protocols', '?'):>6}")


if __name__ == '__main__':
    main()
