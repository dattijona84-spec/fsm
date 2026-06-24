"""
Convert simplified flat output → original nodes+relations format.

Input:  step2_subgraphs_{protocol}_simplified.json
        (flat PSMBench format: states list + transitions with from/event/action/to)

Output: step2_subgraphs_{protocol}_simplified_nodes.json
        (original schema: Transition as node, OUTGOING + TO_STATE relations)

Why: step2_simplified.py uses flat format to avoid TO_STATE omission. This
converter bridges it back to the standard nodes+relations format so the
output feeds cleanly into step3_cross_section_fusion and fuse_and_eval.

Usage:
    python convert_simplified_to_nodes.py SIP
    python convert_simplified_to_nodes.py SIP --merged  # also convert merged file
"""

import json, os, sys, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)

from exp1_kg.config import RESULTS_DIR


def convert_per_section(flat_results):
    """Convert a list of per-section flat extractions to nodes+relations format.

    Each item in flat_results is:
        {"section_tag": ..., "extracted": {"states": [...], "transitions": [...], ...}, ...}
        or {"error": ..., "section_tag": ...}

    Returns a list of the same length, with extracted replaced by {nodes, relations}.
    """
    converted = []
    for item in flat_results:
        if item.get("error"):
            converted.append(item)
            continue

        ext = item.get("extracted", {})
        nodes, relations, state_id_map = _flat_to_nodes_and_relations(ext)
        converted.append({
            "section_tag": item.get("section_tag", ""),
            "extracted": {"nodes": nodes, "relations": relations},
            "validation": {
                "stats": {
                    "node_count": len(nodes),
                    "relation_count": len(relations),
                    "node_types": dict(_count_types(nodes)),
                },
                "errors": [],
                "valid": len(nodes) > 0,
            },
            "error": None,
        })
    return converted


def convert_merged(merged):
    """Convert a single merged flat state machine to nodes+relations format."""
    nodes, relations, _ = _flat_to_nodes_and_relations(merged)
    return {"nodes": nodes, "relations": relations}


def _flat_to_nodes_and_relations(ext):
    """Core conversion logic.

    Flat input:
        {"states": ["CLOSED","LISTEN"], "initial_state":"CLOSED",
         "final_states":["CLOSED"], "transitions":[{from,event,action,to},...]}

    Nodes+relations output:
        State nodes:  id="s0", type="State", properties={name, is_initial, is_final}
        Transition nodes: id="t0", type="Transition", properties={name=event, description=action}
        OUTGOING: State→Transition
        TO_STATE: Transition→State
    """
    states = ext.get("states", [])
    transitions = ext.get("transitions", [])
    initial = ext.get("initial_state")
    finals = set(ext.get("final_states", []))

    nodes = []
    relations = []
    state_id_map = {}  # state_name -> node_id

    # Create State nodes
    for i, s in enumerate(states):
        sid = f"s{i}"
        state_id_map[s] = sid
        nodes.append({
            "id": sid,
            "type": "State",
            "properties": {
                "name": s,
                "description": "",
                "is_initial": s == initial,
                "is_final": s in finals,
            },
        })

    # Create Transition nodes + relations
    for i, t in enumerate(transitions):
        tid = f"t{i}"
        from_s = t.get("from", "")
        to_s = t.get("to", "")
        event = t.get("event", "")
        action = t.get("action", "")

        nodes.append({
            "id": tid,
            "type": "Transition",
            "properties": {
                "name": event[:80] if event else f"transition_{i}",
                "description": f"{event} → {action}" if action else event,
            },
        })

        # OUTGOING: from_state → transition
        if from_s in state_id_map:
            relations.append({
                "type": "OUTGOING",
                "from": state_id_map[from_s],
                "to": tid,
            })

        # TO_STATE: transition → to_state
        if to_s in state_id_map:
            relations.append({
                "type": "TO_STATE",
                "from": tid,
                "to": state_id_map[to_s],
            })

    return nodes, relations, state_id_map


def _count_types(nodes):
    from collections import Counter
    return Counter(n["type"] for n in nodes)


def main():
    parser = argparse.ArgumentParser(
        description="Convert simplified flat output to original nodes+relations format")
    parser.add_argument("protocol", help="Protocol name (e.g. SIP)")
    parser.add_argument("--merged", action="store_true",
                        help="Also convert the merged file")
    args = parser.parse_args()
    proto = args.protocol.upper()

    # 1. Convert per-section results
    in_path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{proto}_simplified.json")
    if not os.path.exists(in_path):
        print(f"ERROR: {in_path} not found. Run step2_simplified.py {proto} first.")
        sys.exit(1)

    print(f"Loading: {in_path}")
    with open(in_path, "r", encoding="utf-8") as f:
        flat_results = json.load(f)

    converted = convert_per_section(flat_results)

    out_path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{proto}_simplified_nodes.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, indent=2, ensure_ascii=False)

    total_nodes = sum(
        (c.get("extracted") or {}).get("nodes", []) and
        len(c["extracted"]["nodes"]) for c in converted if not c.get("error"))
    total_rels = sum(
        (c.get("extracted") or {}).get("relations", []) and
        len(c["extracted"]["relations"]) for c in converted if not c.get("error"))
    print(f"Converted: {total_nodes} nodes, {total_rels} relations ({len(converted)} sections)")
    print(f"Saved: {out_path}")

    # 2. Optionally convert merged
    if args.merged:
        merged_in = os.path.join(RESULTS_DIR, f"step2_subgraphs_{proto}_simplified_merged.json")
        if os.path.exists(merged_in):
            with open(merged_in, "r", encoding="utf-8") as f:
                merged_flat = json.load(f)
            merged_nodes = convert_merged(merged_flat)
            merged_out = merged_in.replace(".json", "_nodes.json")
            with open(merged_out, "w", encoding="utf-8") as f:
                json.dump(merged_nodes, f, indent=2, ensure_ascii=False)
            print(f"Merged saved: {merged_out}")


if __name__ == "__main__":
    main()
