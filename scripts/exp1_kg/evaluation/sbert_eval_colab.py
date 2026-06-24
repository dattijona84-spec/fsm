"""
SBERT evaluation for PSMBench reproduction — EXACT original eval_fsm_sim.py logic.

Matches https://github.com/Zilinlin/RFC_PSM_Benchmark eval_fsm_sim.py exactly:
    - Sentence-BERT (all-MiniLM-L6-v2)
    - Greedy state matching (multiple extracted states can match same GT state)
    - Greedy transition matching: max(event_sim, action_sim) >= 0.5
    - Same preprocess_state_name, compute_similarity, match_states,
      match_transitions_combined_event_action, compute_match_metrics

Usage (Colab):
    1. Upload all_results_for_sbert.json
    2. !pip install sentence-transformers
    3. Run this script
"""

import json
import re
import os
import numpy as np
from sentence_transformers import SentenceTransformer, util

THRESHOLD = 0.5

print("Loading all-MiniLM-L6-v2...")
model = SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# EXACT copy of original PSMBench eval_fsm_sim.py functions
# ============================================================

def preprocess_state_name(state_name):
    state_name = state_name.lower()
    state_name = re.sub(r"[\W_]+", " ", state_name)
    state_name = re.sub(r"([a-z])([A-Z])", r"\1 \2", state_name)
    state_name = state_name.strip()
    return state_name


def match_states(source_states, target_states, threshold):
    """Original greedy matching — NOT Hungarian."""
    source_clean = [preprocess_state_name(s) for s in source_states]
    target_clean = [preprocess_state_name(t) for t in target_states]

    source_embeddings = model.encode(source_clean, normalize_embeddings=True)
    target_embeddings = model.encode(target_clean, normalize_embeddings=True)

    similarity_matrix = util.pytorch_cos_sim(source_embeddings, target_embeddings).numpy()

    matches = []
    for i, src in enumerate(source_states):
        best_idx = np.argmax(similarity_matrix[i])
        best_score = similarity_matrix[i][best_idx]
        best_match = target_states[best_idx]
        matches.append((src, best_match if best_score >= threshold else None, best_score))

    unmatched = [t for i, t in enumerate(target_states) if i not in np.argmax(similarity_matrix, axis=0)]
    return matches, unmatched


def compute_similarity(a, b):
    emb1 = model.encode(a, convert_to_tensor=True)
    emb2 = model.encode(b, convert_to_tensor=True)
    return util.cos_sim(emb1, emb2).item()


def match_transitions_combined_event_action(trans1, trans2, threshold=0.5, if_partial=True):
    """Original greedy transition matching."""
    matched = []
    unmatched = []
    fully_correct = 0
    trans2_copy = trans2.copy()

    for t1 in trans1:
        found = False
        for t2 in list(trans2_copy):
            from_score = compute_similarity(t1.get("from", ""), t2.get("from", ""))
            to_score = compute_similarity(t1.get("to", ""), t2.get("to", ""))
            from_match = from_score >= threshold
            to_match = to_score >= threshold

            if if_partial:
                ev_score = compute_similarity(t1.get("event", ""), t2.get("event", ""))
                action_score = compute_similarity(t1.get("action", ""), t2.get("action", ""))
                combined_score = max(ev_score, action_score)
            else:
                label1 = t1.get("event", "") + t1.get("action", "")
                label2 = t2.get("event", "") + t2.get("action", "")
                combined_score = compute_similarity(label1, label2)

            if from_match and to_match and combined_score >= threshold:
                matched.append((t1, t2))
                fully_correct += 1
                trans2_copy.remove(t2)
                found = True
                break

        if not found:
            unmatched.append(t1)

    return matched, unmatched, fully_correct


def compute_match_metrics(matched, gt_trans, ex_trans):
    tp = len(matched)
    fn = len(gt_trans) - tp
    fp = len(ex_trans) - tp
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return precision, recall, f1


# ============================================================
# Evaluation
# ============================================================

def evaluate_one(proto, data):
    ext = data.get("extracted", {})
    gt = data.get("ground_truth", {})

    ext_states = ext.get("states", [])
    gt_states = gt.get("states", [])
    ext_trans = ext.get("transitions", [])
    gt_trans = gt.get("transitions", [])

    # State matching (original greedy)
    state_matches, unmatched_gt = match_states(ext_states, gt_states, THRESHOLD)
    matched_states = sum(1 for _, tgt, _ in state_matches if tgt is not None)

    s_p = matched_states / len(ext_states) if ext_states else 0
    s_r = matched_states / len(gt_states) if gt_states else 0
    s_f1 = 2 * s_p * s_r / (s_p + s_r) if (s_p + s_r) > 0 else 0

    # Transition matching (original greedy, if_partial=True)
    matched_t, unmatched_t, full_cnt = match_transitions_combined_event_action(
        ext_trans, gt_trans, threshold=THRESHOLD, if_partial=True
    )
    t_p, t_r, t_f1 = compute_match_metrics(matched_t, gt_trans, ext_trans)

    combined = (s_f1 + t_f1) / 2

    print(f"  {proto:6s}  S={s_f1:.4f} (P={s_p:.3f} R={s_r:.3f})  "
          f"T={t_f1:.4f} (P={t_p:.3f} R={t_r:.3f})  C={combined:.4f}  "
          f"({len(ext_states)}/{len(gt_states)}s, {len(ext_trans)}/{len(gt_trans)}t)")

    return {
        "states": {"precision": round(s_p, 4), "recall": round(s_r, 4), "f1": round(s_f1, 4)},
        "transitions": {"precision": round(t_p, 4), "recall": round(t_r, 4), "f1": round(t_f1, 4)},
        "combined_f1": round(combined, 4),
    }


def main():
    path = "all_results_for_sbert.json"
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Upload it first.")
        return

    with open(path, encoding="utf-8") as f:
        all_data = json.load(f)

    print(f"SBERT Evaluation (original PSMBench logic)")
    print(f"Model: all-MiniLM-L6-v2  |  Threshold: {THRESHOLD}")
    print(f"Protocols: {len(all_data)}")
    print()

    results = {}
    for proto in sorted(all_data.keys()):
        data = all_data[proto]
        if isinstance(data.get("extracted"), dict) and data["extracted"].get("states"):
            results[proto] = evaluate_one(proto, data)
        else:
            print(f"  {proto:6s}  SKIP (merge failed)")

    if results:
        sf1 = np.mean([r["states"]["f1"] for r in results.values()])
        tf1 = np.mean([r["transitions"]["f1"] for r in results.values()])
        comb = (sf1 + tf1) / 2
        print(f"\nMacro-avg ({len(results)} protocols):")
        print(f"  State-F1:  {sf1:.4f}")
        print(f"  Trans-F1:  {tf1:.4f}")
        print(f"  Combined:  {comb:.4f}")

        with open("sbert_eval_results.json", "w", encoding="utf-8") as f:
            json.dump({
                "per_protocol": results,
                "macro_avg": {
                    "state_f1": round(sf1, 4),
                    "trans_f1": round(tf1, 4),
                    "combined_f1": round(comb, 4),
                }
            }, f, indent=2, ensure_ascii=False)
        print(f"\nSaved: sbert_eval_results.json")


if __name__ == "__main__":
    main()
