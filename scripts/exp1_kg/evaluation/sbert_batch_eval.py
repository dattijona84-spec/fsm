"""
Standalone SBERT batch evaluation — runs on Colab or any Python 3.11+ environment.

Usage:
    python sbert_batch_eval.py

Requires: pip install sentence-transformers scipy numpy

Path layout (relative to experiments/):
    datasets/psmbench/                   — 14 protocols, each with *_state_machine.json
    results/exp1/step3_fused_<PROTO>.json
    results/exp1/baseline1_e2e_llm.json
    results/exp1/baseline2_rag_extract.json
    results/exp1/ablation/step3_fused_ablation{1,2}_TCP.json
"""

import json
import os
import re
import sys
import numpy as np

# ============================================================
# Config
# ============================================================
PROTOCOLS = [
    "TCP", "BGP", "DCCP", "DHCP", "FTP", "IMAP", "MQTT",
    "NNTP", "POP3", "PPP", "PPTP", "RTSP", "SIP", "SMTP",
]
STATE_THRESHOLD = 0.5
TRANSITION_THRESHOLD = 0.5
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(SCRIPT_DIR, "..", "..", "..")  # experiments/
GT_DIR = os.path.join(EXP_DIR, "datasets", "psmbench")
RESULTS_EXP1 = os.path.join(EXP_DIR, "results", "exp1")

# ============================================================
# SBERT model (lazy load)
# ============================================================
_SBERT_MODEL = None

def get_sbert_model():
    global _SBERT_MODEL
    if _SBERT_MODEL is None:
        print("  Loading SBERT model all-MiniLM-L6-v2 ...")
        from sentence_transformers import SentenceTransformer
        _SBERT_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        print("  Done.")
    return _SBERT_MODEL

def sbert_sim(a: str, b: str) -> float:
    from sentence_transformers import util
    model = get_sbert_model()
    emb1 = model.encode(a, convert_to_tensor=True)
    emb2 = model.encode(b, convert_to_tensor=True)
    return float(util.cos_sim(emb1, emb2).item())

# ============================================================
# State name preprocessing
# ============================================================
STATE_ABBREV_MAP = {
    "syn rcvd": "syn received", "syn sent": "syn sent",
    "estab": "established", "fin wait1": "fin wait 1",
    "fin wait2": "fin wait 2", "time wait": "time wait",
    "last ack": "last ack", "close wait": "close wait",
}

def preprocess_state_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[\W_]+", " ", name)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    name = " ".join(name.split())
    return STATE_ABBREV_MAP.get(name, name)

# ============================================================
# Evaluation
# ============================================================
def evaluate_states(extracted_states, gt_states, threshold=STATE_THRESHOLD):
    ext_clean = [preprocess_state_name(s) for s in extracted_states]
    gt_clean = [preprocess_state_name(s) for s in gt_states]
    if len(ext_clean) == 0 or len(gt_clean) == 0:
        return [], set(), len(gt_clean), len(extracted_states)

    n_ext, n_gt = len(ext_clean), len(gt_clean)
    sim_matrix = np.zeros((n_ext, n_gt))
    for i in range(n_ext):
        for j in range(n_gt):
            sim_matrix[i, j] = sbert_sim(ext_clean[i], gt_clean[j])

    from scipy.optimize import linear_sum_assignment
    cost = 1.0 - sim_matrix
    row_ind, col_ind = linear_sum_assignment(cost)

    matched_indices = set()
    for ext_idx, gt_idx in zip(row_ind, col_ind):
        if sim_matrix[ext_idx, gt_idx] >= threshold:
            matched_indices.add(ext_idx)

    unmatched_gt = len(gt_states) - len(matched_indices)
    unmatched_ext = len(extracted_states) - len(matched_indices)
    return None, matched_indices, unmatched_gt, unmatched_ext

def evaluate_transitions(extracted_trans, gt_trans, threshold=TRANSITION_THRESHOLD):
    fully_correct = 0
    gt_remaining = list(gt_trans)
    for t1 in extracted_trans:
        for t2 in list(gt_remaining):
            from_sim = sbert_sim(
                preprocess_state_name(t1.get("from", "")),
                preprocess_state_name(t2.get("from", "")))
            to_sim = sbert_sim(
                preprocess_state_name(t1.get("to", "")),
                preprocess_state_name(t2.get("to", "")))
            ev_sim = sbert_sim(t1.get("event", ""), t2.get("event", ""))
            act_sim = sbert_sim(t1.get("action", ""), t2.get("action", ""))
            combined = max(ev_sim, act_sim)
            if from_sim >= threshold and to_sim >= threshold and combined >= threshold:
                fully_correct += 1
                gt_remaining.remove(t2)
                break
    return None, fully_correct

def compute_metrics(num_correct, num_extracted, num_gt):
    precision = num_correct / num_extracted if num_extracted > 0 else 0.0
    recall = num_correct / num_gt if num_gt > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "correct": num_correct,
            "extracted": num_extracted, "ground_truth": num_gt}

def evaluate_one(extracted, ground_truth):
    gt_states = ground_truth.get("states", [])
    ext_states = extracted.get("states", [])
    _, matched, ugt, uext = evaluate_states(ext_states, gt_states)
    state_correct = len(matched)
    sm = compute_metrics(state_correct, len(ext_states), len(gt_states))

    gt_trans = ground_truth.get("transitions", [])
    ext_trans = extracted.get("transitions", [])
    _, trans_correct = evaluate_transitions(ext_trans, gt_trans)
    tm = compute_metrics(trans_correct, len(ext_trans), len(gt_trans))

    combined = round((sm["f1"] + tm["f1"]) / 2, 4)
    return {"state_f1": sm["f1"], "trans_f1": tm["f1"], "combined_f1": combined,
            "state_p": sm["precision"], "state_r": sm["recall"],
            "trans_p": tm["precision"], "trans_r": tm["recall"],
            "ext_states": len(ext_states), "gt_states": len(gt_states),
            "ext_trans": len(ext_trans), "gt_trans": len(gt_trans),
            "state_correct": state_correct, "trans_correct": trans_correct}

# ============================================================
# Data loading
# ============================================================
def load_ground_truth():
    gt = {}
    for proto in PROTOCOLS:
        proto_dir = os.path.join(GT_DIR, proto)
        files = [f for f in os.listdir(proto_dir) if f.endswith("_state_machine.json")]
        if files:
            with open(os.path.join(proto_dir, files[0]), "r", encoding="utf-8") as f:
                gt[proto] = json.load(f)
    return gt

def load_step3_results():
    """Load Our Method step3 fused results from results/exp1/."""
    results = {}
    for proto in PROTOCOLS:
        path = os.path.join(RESULTS_EXP1, f"step3_fused_{proto}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            results[proto] = data.get("state_machine", {})
    return results

def load_baseline_results(filename):
    """Load baseline results (format: {proto: {extracted, ground_truth}})."""
    path = os.path.join(RESULTS_EXP1, filename)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {proto: v.get("extracted", {}) for proto, v in data.items()}

def load_ablation_results():
    """Load ablation step3 fused results (TCP only)."""
    results = {}
    for ab_name, fname in [("ablation1", "step3_fused_ablation1_TCP.json"),
                            ("ablation2", "step3_fused_ablation2_TCP.json")]:
        path = os.path.join(RESULTS_EXP1, "ablation", fname)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            results[ab_name] = {"TCP": data.get("state_machine", {})}
    return results

# ============================================================
# Main
# ============================================================
def main():
    print("=" * 75)
    print("  SBERT Batch Evaluation — 14 Protocols × 5 Methods")
    print("  Model: all-MiniLM-L6-v2  |  Threshold: 0.5")
    print("=" * 75)

    # Load ground truth
    print("\n[1/3] Loading ground truth ...")
    gt = load_ground_truth()
    print(f"  Loaded {len(gt)} protocols.")

    # Load all methods
    print("\n[2/3] Loading method outputs ...")
    methods = {}
    methods["Our Method"] = load_step3_results()
    methods["Baseline 1 (SP-E2E)"] = load_baseline_results("baseline1_e2e_llm.json")
    methods["Baseline 2 (RAG)"] = load_baseline_results("baseline2_rag_extract.json")
    ablation = load_ablation_results()
    if "ablation1" in ablation:
        methods["Ablation 1 (-Step1)"] = ablation["ablation1"]
    if "ablation2" in ablation:
        methods["Ablation 2 (-Ontology)"] = ablation["ablation2"]
    for name, data in methods.items():
        print(f"  {name}: {len(data)} protocols")

    # Evaluate
    print("\n[3/3] Running SBERT evaluation ...")
    all_results = {}

    for method_name, method_data in methods.items():
        print(f"\n{'─'*60}")
        print(f"  {method_name}")
        print(f"{'─'*60}")

        state_f1s, trans_f1s, combineds = [], [], []
        per_proto = {}

        for proto in PROTOCOLS:
            if proto not in method_data or proto not in gt:
                continue
            m = evaluate_one(method_data[proto], gt[proto])
            per_proto[proto] = m
            state_f1s.append(m["state_f1"])
            trans_f1s.append(m["trans_f1"])
            combineds.append(m["combined_f1"])
            print(f"  {proto:<6}  S-F1={m['state_f1']:.3f}  T-F1={m['trans_f1']:.3f}  Comb={m['combined_f1']:.3f}")

        macro_state = round(np.mean(state_f1s), 4) if state_f1s else 0.0
        macro_trans = round(np.mean(trans_f1s), 4) if trans_f1s else 0.0
        macro_comb = round((macro_state + macro_trans) / 2, 4)

        all_results[method_name] = {
            "macro_state_f1": macro_state,
            "macro_trans_f1": macro_trans,
            "macro_combined_f1": macro_comb,
            "n_protocols": len(state_f1s),
            "per_protocol": per_proto,
        }

        print(f"  {'─'*40}")
        print(f"  MACRO (n={len(state_f1s)}): S-F1={macro_state:.4f}  T-F1={macro_trans:.4f}  Comb={macro_comb:.4f}")

    # Final summary table
    print("\n")
    print("=" * 75)
    print("  FINAL COMPARISON TABLE (SBERT)")
    print("=" * 75)
    header = f"  {'Method':<30} {'N':<4} {'State-F1':<9} {'Trans-F1':<9} {'Combined':<9}"
    print(header)
    print(f"  {'─'*30} {'─'*4} {'─'*9} {'─'*9} {'─'*9}")
    for method_name, result in all_results.items():
        print(f"  {method_name:<30} {result['n_protocols']:<4} "
              f"{result['macro_state_f1']:<9.4f} {result['macro_trans_f1']:<9.4f} "
              f"{result['macro_combined_f1']:<9.4f}")

    # Per-protocol detail
    print("\n")
    print("=" * 75)
    print("  PER-PROTOCOL COMBINED F1 (SBERT)")
    print("=" * 75)
    method_names = list(all_results.keys())
    header = f"  {'Proto':<7}" + "".join(f" {m[:20]:<21}" for m in method_names)
    print(header)
    print(f"  {'─'*7}" + "".join(f" {'─'*21}" for _ in method_names))
    for proto in PROTOCOLS:
        row = f"  {proto:<7}"
        for mn in method_names:
            val = all_results[mn].get("per_protocol", {}).get(proto, {}).get("combined_f1", None)
            row += f" {val:.3f}" if val is not None else f" {'—':>21}"
        print(row)

    # Save
    out_path = os.path.join(os.path.dirname(SCRIPT_DIR), "sbert_evaluation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")

if __name__ == "__main__":
    main()
