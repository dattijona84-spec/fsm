"""
Source-section filter + standard step3 fusion (no A+D filter).

Strategy: Only keep extraction units from sections whose titles contain
FSM-related keywords. Feed through standard step3 dedup/reconcile/rewrite
pipeline, skip the problematic A+D confidence filter.

Usage: python source_filter_fuse.py BGP DCCP DHCP IMAP POP3
"""

import json, os, sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from exp1_kg.config import RESULTS_DIR, load_protocol_data
from step3_cross_section_fusion import (
    deduplicate_nodes, reconcile_all, rewrite_relations,
    deduplicate_transitions, reconstruct_state_machine,
    run_consistency_checks,
)

# Per-protocol FSM section keywords (NOT GT-dependent — based on RFC structure)
FSM_KEYWORDS = {
    "BGP": ["Finite State Machine", "FSM"],
    "DCCP": ["Event Processing"],
    "DHCP": ["Client-server protocol", "Server behavior", "Client behavior"],
    "IMAP": ["State", "Command"],
    "POP3": ["State", "Command", "Operation"],
}


def source_filter(subgraphs, proto):
    """Keep only subgraphs from FSM-titled sections."""
    keywords = FSM_KEYWORDS.get(proto, ["State Machine", "FSM"])
    kept = []
    skipped_null = 0
    for sg in subgraphs:
        if sg.get("extracted") is None:
            skipped_null += 1
            continue
        tag = sg.get("section_tag", "")
        if any(kw.lower() in tag.lower() for kw in keywords):
            kept.append(sg)
    total_n = sum(len(sg["extracted"]["nodes"]) for sg in kept)
    total_r = sum(len(sg["extracted"].get("relations", [])) for sg in kept)
    print(f"  Source filter: {len(kept)}/{len(subgraphs)} sections kept "
          f"({total_n} nodes, {total_r} relations)"
          f"{f', {skipped_null} null skipped' if skipped_null else ''}")
    return kept


def fuse_and_save(proto, subgraphs):
    """Run standard step3 fusion pipeline, skip A+D filter."""
    # 2-3: Dedup
    global_merged, id_mapping = deduplicate_nodes(subgraphs)
    local_n = sum(len(sg["extracted"]["nodes"]) for sg in subgraphs)
    print(f"  Dedup: {local_n} → {len(global_merged)}")

    # 4: Reconcile
    global_nodes = reconcile_all(global_merged)
    types = Counter(n["type"] for n in global_nodes)
    print(f"  Types: {dict(types)}")

    # 5: Rewrite relations
    global_relations = rewrite_relations(subgraphs, id_mapping)
    print(f"  Relations: {len(global_relations)}")

    # 6: Dedup transitions
    global_nodes, global_relations, removed = deduplicate_transitions(
        global_nodes, global_relations)
    print(f"  Trans dedup: {removed} removed, {len(global_relations)} remain")

    # 7: Reconstruct state machine (SKIP 8: A+D filter)
    sm = reconstruct_state_machine(global_nodes, global_relations)
    print(f"  States: {len(sm['states'])}, Transitions: {len(sm['transitions'])}")
    print(f"  Initial: {sm.get('initial_state', '?')}")

    # 9: Consistency checks
    issues = run_consistency_checks(sm, global_nodes, global_relations)
    n_errors = sum(1 for i in issues if "ERROR" in str(i))
    n_warns = len(issues) - n_errors
    print(f"  Issues: {n_errors} errors, {n_warns} warnings")

    # Save
    result = {
        "protocol": proto,
        "nodes": global_nodes,
        "relations": global_relations,
        "state_machine": sm,
        "consistency_issues": [str(i) for i in issues],
    }
    out_path = os.path.join(RESULTS_DIR, f"step3_fused_{proto}_filtered.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {out_path}")
    return result


def main():
    protos = sys.argv[1:] if len(sys.argv) > 1 else ["BGP", "DCCP"]
    for proto in protos:
        print(f"\n{'='*60}")
        print(f"  {proto}")
        print(f"{'='*60}")

        # Ensure fixed step2 data is in place
        fixed_path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{proto}_fixed.json")
        std_path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{proto}.json")

        if os.path.exists(fixed_path):
            # Backup current std if it exists
            if os.path.exists(std_path):
                bak = std_path.replace(".json", "_prefilter_bak.json")
                if not os.path.exists(bak):
                    import shutil
                    shutil.copy2(std_path, bak)
            # Copy fixed to std
            import shutil
            shutil.copy2(fixed_path, std_path)
            with open(std_path, encoding="utf-8") as f:
                subgraphs_raw = json.load(f)
        elif os.path.exists(std_path):
            with open(std_path, encoding="utf-8") as f:
                subgraphs_raw = json.load(f)
        else:
            print(f"  No step2 data for {proto}, skipping")
            continue

        # Filter and fuse
        filtered = source_filter(subgraphs_raw, proto)
        if not filtered:
            print(f"  WARNING: No sections matched FSM keywords!")
            continue
        fuse_and_save(proto, filtered)


if __name__ == "__main__":
    main()
