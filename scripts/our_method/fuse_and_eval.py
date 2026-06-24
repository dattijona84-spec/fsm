"""
Lightweight step3 fusion WITHOUT A+D confidence filter + SBERT eval placeholder.
Use this for protocols extracted with chat-model (two-stage) where the
Step 1 hints are unreliable.

Usage: python fuse_and_eval.py BGP DCCP
"""

import json, os, sys, re

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from exp1_kg.config import RESULTS_DIR, load_protocol_data
from step3_cross_section_fusion import (
    deduplicate_nodes, reconcile_properties, rewrite_relations,
    deduplicate_transitions, reconstruct_state_machine,
    run_consistency_checks, _node_confidence,
)


def light_fuse(protocol: str) -> dict:
    """Fuse subgraphs WITHOUT A+D confidence filter."""
    # Load step2 data
    step2_path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{protocol}.json")
    with open(step2_path, encoding="utf-8") as f:
        subgraphs = json.load(f)
    subgraphs = [sg for sg in subgraphs if sg.get("extracted") is not None]
    print(f"Loaded {len(subgraphs)} subgraphs")

    # Count
    total_nodes = sum(len(sg["extracted"]["nodes"]) for sg in subgraphs)
    total_rels = sum(len(sg["extracted"].get("relations", [])) for sg in subgraphs)
    print(f"Local: {total_nodes} nodes, {total_rels} relations")

    # Dedup — pass subgraphs directly with section_tag
    dedup_result = deduplicate_nodes(subgraphs)
    # deduplicate_nodes returns (global_nodes, id_mapping) but is called
    # as part of the fusion pipeline. Check actual return signature.
    global_nodes = dedup_result[0] if isinstance(dedup_result, tuple) else dedup_result
    print(f"Dedup: {total_nodes} → {len(global_nodes)}")

    # Reconcile properties
    reconcile_properties(global_nodes)
    ntypes = {}
    for n in global_nodes:
        ntypes[n.get("type", "?")] = ntypes.get(n.get("type", "?"), 0) + 1
    print(f"Types: {ntypes}")

    # Rewrite relations — needs subgraphs with section_tag + id_mapping
    from step3_cross_section_fusion import rewrite_relations
    # Collect all relations
    all_relations = []
    for sg in subgraphs:
        all_relations.extend(sg["extracted"].get("relations", []))
    try:
        global_relations = rewrite_relations(all_relations, global_nodes)
    except TypeError:
        # rewrite_relations might also take subgraphs
        global_relations = rewrite_relations(subgraphs, global_nodes)
    print(f"Relations: {len(all_relations)} → {len(global_relations)}")

    # Minimal consistency check
    issues = run_consistency_checks(sm, global_nodes, global_relations)
    print(f"Issues: {len(issues)}")

    # Also save the state machine for evaluation
    result = {
        "protocol": protocol,
        "state_machine": sm,
        "nodes": global_nodes,
        "relations": global_relations,
        "consistency_issues": [str(i) for i in issues],
    }

    out_path = os.path.join(RESULTS_DIR, f"step3_fused_{protocol}_light.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")
    return result


def evaluate_with_sbert(protocol, sm_dict):
    """Quick evaluation using char n-gram TF-IDF as SBERT proxy.
    For real SBERT, re-run on Colab with this state_machine output."""
    data = load_protocol_data(protocol)
    gt = data["ground_truth"]

    # State matching (simple char-level similarity)
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
    ext_states = sm_dict.get("states", [])
    gt_states = gt.get("states", [])

    if not ext_states or not gt_states:
        s_f1 = 0.0
    else:
        # Compute similarity matrix
        all_names = ext_states + gt_states
        vec.fit(all_names)
        ext_vec = vec.transform(ext_states)
        gt_vec = vec.transform(gt_states)
        sim = (ext_vec @ gt_vec.T).toarray()

        from scipy.optimize import linear_sum_assignment
        cost = 1.0 - sim
        ri, ci = linear_sum_assignment(cost)
        matched = sum(1 for i, j in zip(ri, ci) if sim[i, j] >= 0.5)
        p = matched / len(ext_states) if ext_states else 0
        r = matched / len(gt_states) if gt_states else 0
        s_f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

    # Transition matching (char-level)
    ext_trans = sm_dict.get("transitions", [])
    gt_trans = gt.get("transitions", [])

    if not ext_trans or not gt_trans:
        t_f1 = 0.0
    else:
        # Preprocess state names for transition matching
        def norm(name):
            return re.sub(r"[\W_]+", " ", name.lower()).strip()

        matched_t = 0
        gt_remaining = list(gt_trans)
        for t1 in ext_trans:
            for t2 in list(gt_remaining):
                f1_norm = norm(t1.get("from", ""))
                f2_norm = norm(t2.get("from", ""))
                t1_norm = norm(t1.get("to", ""))
                t2_norm = norm(t2.get("to", ""))

                all_texts = [f1_norm, f2_norm, t1_norm, t2_norm,
                            t1.get("event", ""), t2.get("event", ""),
                            t1.get("action", ""), t2.get("action", "")]
                vec.fit([t for t in all_texts if t])
                fv1 = vec.transform([f1_norm, t1_norm])
                fv2 = vec.transform([f2_norm, t2_norm])
                from_sim = float((fv1[0] @ fv2[0].T).toarray()[0, 0])
                to_sim = float((fv1[1] @ fv2[1].T).toarray()[0, 0])

                ev_texts = [t1.get("event", ""), t2.get("event", ""),
                           t1.get("action", ""), t2.get("action", "")]
                ev_texts = [t for t in ev_texts if t]
                if ev_texts:
                    vec.fit(ev_texts)
                    ev_vecs = vec.transform(ev_texts)
                    ev_sim = max(float((ev_vecs[0] @ ev_vecs[1].T).toarray()[0, 0]),
                                float((ev_vecs[2] @ ev_vecs[3].T).toarray()[0, 0])
                                if len(ev_texts) > 3 else 0)
                else:
                    ev_sim = 0

                if from_sim >= 0.5 and to_sim >= 0.5 and ev_sim >= 0.5:
                    matched_t += 1
                    gt_remaining.remove(t2)
                    break

        tp = matched_t / len(ext_trans) if ext_trans else 0
        tr = matched_t / len(gt_trans) if gt_trans else 0
        t_f1 = 2 * tp * tr / (tp + tr) if (tp + tr) > 0 else 0

    combined = (s_f1 + t_f1) / 2
    return s_f1, t_f1, combined, len(ext_states), len(gt_states), len(ext_trans), len(gt_trans)


if __name__ == "__main__":
    import sys
    protos = sys.argv[1:] if len(sys.argv) > 1 else ["BGP", "DCCP"]
    for proto in protos:
        print(f"\n{'='*60}")
        print(f"  {proto} — Light Fusion + Char N-Gram Eval")
        print(f"{'='*60}")
        result = light_fuse(proto)
        sf1, tf1, comb, ns, ngs, nt, ngt = evaluate_with_sbert(
            proto, result["state_machine"])
        print(f"  State-F1={sf1:.3f}  Trans-F1={tf1:.3f}  Combined={comb:.3f}")
        print(f"  States: {ns} ext / {ngs} gt  |  Trans: {nt} ext / {ngt} gt")
