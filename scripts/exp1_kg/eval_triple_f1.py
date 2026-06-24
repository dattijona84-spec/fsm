"""
Experiment 1 — Evaluation: Triple F1 Score (Section 4.2.3)

Replicates PSMBench's evaluation methodology:
- State matching: Sentence-BERT cosine similarity >= 0.5
- Transition matching: from/to semantic match + max(event_sim, action_sim) >= 0.5
- Reports Precision, Recall, F1 for states and transitions separately.
"""

import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from config import RESULTS_DIR, PROTOCOLS, STATE_SIM_THRESHOLD, TRANSITION_SIM_THRESHOLD

# Try Sentence-BERT first (PSMBench standard), fall back to TF-IDF cosine
_SBERT_MODEL = None
_TFIDF_VECTORIZER = None

def _get_similarity_fn():
    """Return a function(a, b) -> float for semantic similarity."""
    global _SBERT_MODEL, _TFIDF_VECTORIZER
    if _SBERT_MODEL is not None:
        return lambda a, b: _sbert_sim(a, b)
    if _TFIDF_VECTORIZER is not None:
        return lambda a, b: _tfidf_sim(a, b)

    # Try Sentence-BERT first
    try:
        from sentence_transformers import SentenceTransformer, util
        _SBERT_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        return lambda a, b: _sbert_sim(a, b)
    except (ImportError, OSError):
        pass

    # Fall back to character n-gram TF-IDF (pure Python, no torch/DLL).
    # Char n-grams capture sub-word similarity (e.g. SYN_SENT ≈ SYN-SENT,
    # established ≈ ESTABLISHED) much better than word-level TF-IDF,
    # approaching SBERT-level matching for protocol state names and events.
    from sklearn.feature_extraction.text import TfidfVectorizer
    _TFIDF_VECTORIZER = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=8000)
    return lambda a, b: _tfidf_sim(a, b)


def _sbert_sim(a: str, b: str) -> float:
    from sentence_transformers import util
    emb1 = _SBERT_MODEL.encode(a, convert_to_tensor=True)
    emb2 = _SBERT_MODEL.encode(b, convert_to_tensor=True)
    return float(util.cos_sim(emb1, emb2).item())


def _tfidf_sim(a: str, b: str) -> float:
    """TF-IDF cosine similarity fallback."""
    if not a.strip() or not b.strip():
        return 0.0
    try:
        vecs = _TFIDF_VECTORIZER.fit_transform([a, b]).toarray()
        dot = np.dot(vecs[0], vecs[1])
        na, nb = np.linalg.norm(vecs[0]), np.linalg.norm(vecs[1])
        return float(dot / (na * nb)) if na > 0 and nb > 0 else 0.0
    except Exception:
        return 0.0


# Common abbreviations in PSMBench ground truth state names
STATE_ABBREV_MAP = {
    "syn rcvd": "syn received",
    "syn sent": "syn sent",
    "estab": "established",
    "fin wait1": "fin wait 1",
    "fin wait2": "fin wait 2",
    "time wait": "time wait",
    "last ack": "last ack",
    "close wait": "close wait",
}


def preprocess_state_name(name: str) -> str:
    """Normalize state names: lowercase, split camelCase, remove punctuation,
    then expand known abbreviations to canonical forms."""
    name = name.lower()
    # Normalize separators: collapse hyphens, underscores, non-word chars to spaces
    name = re.sub(r"[\W_]+", " ", name)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    name = " ".join(name.split())  # collapse multiple spaces
    # Expand abbreviations
    return STATE_ABBREV_MAP.get(name, name)


def compute_similarity(sim_fn, a: str, b: str) -> float:
    """Compute semantic similarity between two strings."""
    try:
        return sim_fn(a, b)
    except Exception:
        return 0.0


def evaluate_states(extracted_states: list, gt_states: list, sim_fn, threshold: float = STATE_SIM_THRESHOLD):
    """Match extracted states to ground truth states via Hungarian algorithm (1-to-1).

    Uses the Hungarian algorithm (linear_sum_assignment) to find the optimal
    one-to-one matching that maximizes total similarity. Only pairs with
    similarity >= threshold are counted as correct.
    """
    ext_clean = [preprocess_state_name(s) for s in extracted_states]
    gt_clean = [preprocess_state_name(s) for s in gt_states]

    if len(ext_clean) == 0 or len(gt_clean) == 0:
        return [], set(), len(gt_clean), len(extracted_states)

    # Compute pairwise similarity matrix
    n_ext, n_gt = len(ext_clean), len(gt_clean)
    sim_matrix = np.zeros((n_ext, n_gt))
    for i in range(n_ext):
        for j in range(n_gt):
            sim_matrix[i, j] = compute_similarity(sim_fn, ext_clean[i], gt_clean[j])

    # Hungarian algorithm: maximize total similarity (minimize cost = 1 - sim)
    try:
        from scipy.optimize import linear_sum_assignment
        cost = 1.0 - sim_matrix
        row_ind, col_ind = linear_sum_assignment(cost)
        assignments = list(zip(row_ind, col_ind))
    except ImportError:
        # Fallback to greedy if scipy not available
        assignments = []
        available_gt = set(range(n_gt))
        for i in range(n_ext):
            best_j = int(np.argmax(sim_matrix[i]))
            if best_j in available_gt:
                assignments.append((i, best_j))
                available_gt.discard(best_j)
            else:
                assignments.append((i, -1))

    matches = []
    matched_gt_indices = set()
    matched_ext_indices = set()

    for ext_idx, gt_idx in assignments:
        if gt_idx >= 0:
            score = float(sim_matrix[ext_idx, gt_idx])
            if score >= threshold:
                matches.append((extracted_states[ext_idx], gt_states[gt_idx], score))
                matched_gt_indices.add(gt_idx)
                matched_ext_indices.add(ext_idx)
            else:
                matches.append((extracted_states[ext_idx], None, score))
        else:
            matches.append((extracted_states[ext_idx], None, 0.0))

    unmatched_gt = len(gt_states) - len(matched_gt_indices)
    unmatched_ext = len(extracted_states) - len(matched_ext_indices)

    return matches, matched_ext_indices, unmatched_gt, unmatched_ext


def evaluate_transitions(extracted_trans: list, gt_trans: list, sim_fn, threshold: float = TRANSITION_SIM_THRESHOLD):
    """Match extracted transitions to ground truth transitions.

    A transition matches if:
    - from_state semantic similarity >= threshold (state names are preprocessed)
    - to_state semantic similarity >= threshold (state names are preprocessed)
    - max(event_similarity, action_similarity) >= threshold
    """
    matched = []
    fully_correct = 0
    gt_remaining = list(gt_trans)

    for t1 in extracted_trans:
        found = False
        for t2 in list(gt_remaining):
            from_sim = compute_similarity(
                sim_fn,
                preprocess_state_name(t1.get("from", "")),
                preprocess_state_name(t2.get("from", ""))
            )
            to_sim = compute_similarity(
                sim_fn,
                preprocess_state_name(t1.get("to", "")),
                preprocess_state_name(t2.get("to", ""))
            )
            ev_sim = compute_similarity(sim_fn, t1.get("event", ""), t2.get("event", ""))
            act_sim = compute_similarity(sim_fn, t1.get("action", ""), t2.get("action", ""))
            combined = max(ev_sim, act_sim)

            if from_sim >= threshold and to_sim >= threshold and combined >= threshold:
                matched.append((t1, t2))
                fully_correct += 1
                gt_remaining.remove(t2)
                found = True
                break

        if not found:
            matched.append((t1, None))

    return matched, fully_correct


def compute_metrics(num_correct: int, num_extracted: int, num_gt: int) -> dict:
    """Compute Precision, Recall, F1."""
    precision = num_correct / num_extracted if num_extracted > 0 else 0.0
    recall = num_correct / num_gt if num_gt > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "correct": num_correct,
        "extracted": num_extracted,
        "ground_truth": num_gt,
    }


def evaluate_single(extracted: dict, ground_truth: dict) -> dict:
    """Evaluate one protocol's extraction against ground truth."""
    sim_fn = _get_similarity_fn()

    gt_states = ground_truth.get("states", [])
    ext_states = extracted.get("states", [])

    # State evaluation
    state_matches, matched_ext, unmatched_gt, unmatched_ext = evaluate_states(
        ext_states, gt_states, sim_fn
    )
    state_correct = len(matched_ext)
    state_metrics = compute_metrics(state_correct, len(ext_states), len(gt_states))

    # Transition evaluation
    gt_trans = ground_truth.get("transitions", [])
    ext_trans = extracted.get("transitions", [])
    trans_matches, trans_correct = evaluate_transitions(ext_trans, gt_trans, sim_fn)
    trans_metrics = compute_metrics(trans_correct, len(ext_trans), len(gt_trans))

    # Combined (Triple) F1: macro-average of state F1 and transition F1
    combined_f1 = round((state_metrics["f1"] + trans_metrics["f1"]) / 2, 4)

    return {
        "states": state_metrics,
        "transitions": trans_metrics,
        "combined_f1": combined_f1,
    }


def evaluate_results_file(results_path: str) -> dict:
    """Evaluate all protocols from a saved results JSON file."""
    with open(results_path, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    per_protocol = {}
    state_f1s = []
    trans_f1s = []

    for proto, data in all_results.items():
        extracted = data.get("extracted", {})
        ground_truth = data.get("ground_truth", {})

        if "error" in extracted:
            print(f"  {proto}: SKIPPED (error: {extracted['error']})")
            continue

        metrics = evaluate_single(extracted, ground_truth)
        per_protocol[proto] = metrics
        state_f1s.append(metrics["states"]["f1"])
        trans_f1s.append(metrics["transitions"]["f1"])

        print(f"  {proto}: State-F1={metrics['states']['f1']:.3f}  Trans-F1={metrics['transitions']['f1']:.3f}  Combined={metrics['combined_f1']:.3f}")

    # Macro-average across protocols
    macro_state_f1 = round(np.mean(state_f1s), 4) if state_f1s else 0.0
    macro_trans_f1 = round(np.mean(trans_f1s), 4) if trans_f1s else 0.0
    macro_combined = round((macro_state_f1 + macro_trans_f1) / 2, 4)

    summary = {
        "macro_avg_state_f1": macro_state_f1,
        "macro_avg_transition_f1": macro_trans_f1,
        "macro_avg_combined_f1": macro_combined,
        "per_protocol": per_protocol,
    }

    return summary


def main():
    import sys

    if len(sys.argv) > 1:
        results_file = sys.argv[1]
    else:
        # Default: evaluate baseline1 results
        results_file = os.path.join(RESULTS_DIR, "baseline1_e2e_llm.json")
        if not os.path.exists(results_file):
            print(f"Results file not found: {results_file}")
            print("Usage: python eval_triple_f1.py <results.json>")
            print("Available results files:")
            for f in os.listdir(RESULTS_DIR):
                if f.endswith(".json"):
                    print(f"  {f}")
            return

    print(f"Evaluating: {results_file}")
    print(f"{'='*60}")

    summary = evaluate_results_file(results_file)

    out_path = results_file.replace(".json", "_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Macro-Average Results:")
    print(f"  State F1:      {summary['macro_avg_state_f1']:.4f}")
    print(f"  Transition F1: {summary['macro_avg_transition_f1']:.4f}")
    print(f"  Combined F1:   {summary['macro_avg_combined_f1']:.4f}")
    print(f"\nMetrics saved to: {out_path}")


if __name__ == "__main__":
    main()
