"""
Step 3 (Section 3.5): Cross-Section Subgraph Fusion

============================================================================
DESIGN
============================================================================

This module fuses per-subsection mini-subgraphs (from Step 2) into a single
global protocol knowledge graph. Key challenges:

1. ENTITY DEDUPLICATION: The same state (e.g. CLOSED) appears in 6 subsections
   with conflicting properties (is_initial=True vs False).

2. PROPERTY RECONCILIATION: Resolve conflicting boolean/string/numeric properties
   across subsections using majority vote, authority weighting, and type-specific
   rules.

3. RELATION REWRITING: Local node IDs (n1, n2...) must be rewritten to global
   IDs after node merging.

4. TRANSITION DEDUP: After states are merged, transitions that were local to
   different subsections may become semantically identical.

5. STATE MACHINE RECONSTRUCTION: Produce PSMBench-compatible output with states,
   initial_state, final_states, and transitions.

Input:  step2_subgraphs_{PROTOCOL}.json (per-subsection mini-subgraphs)
Output: step3_fused_{PROTOCOL}.json (fused global knowledge graph + state machine)
"""

import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any

# Ensure our_method is importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from our_method.step2_mini_subgraph_extractor import (
    NODE_ONTOLOGY,
    CORE_RELATIONS,
    INTERNAL_RELATIONS,
    TIMER_RELATIONS,
    ALL_RELATIONS,
    VALID_NODE_TYPES,
    VALID_RELATION_TYPES,
    RELATION_BY_NAME,
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "..", "results", "exp1")

# Subsection with the state machine overview — authoritative for boolean state properties
AUTHORITATIVE_STATE_SECTION_KEYWORDS = ["state machine overview", "state machine"]


# ============================================================================
# 1. LOAD
# ============================================================================

def load_subgraphs(protocol: str) -> list[dict]:
    """Load all per-subsection mini-subgraphs for a protocol."""
    path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{protocol}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Step 2 results not found for {protocol}: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# 2. NAME NORMALIZATION & MATCHING
# ============================================================================

def normalize_name(name: str) -> str:
    """Normalize entity names for comparison.

    - Strip leading/trailing whitespace
    - Replace dashes and underscores with spaces (CLOSE-WAIT = CLOSE_WAIT = CLOSE WAIT)
    - Collapse multiple spaces
    - Case-fold to lowercase
    """
    if not name:
        return ""
    # Unify separators: CLOSE-WAIT, CLOSE_WAIT, CLOSE WAIT all → "close wait"
    unified = name.strip().replace("-", " ").replace("_", " ")
    return " ".join(unified.split()).lower()


def _get_node_name(node: dict) -> str:
    """Extract name from either local node (has 'properties') or merged node (has 'property_votes')."""
    props = node.get("properties")
    if props:
        return props.get("name", "") or ""
    # Merged node: use first vote
    votes = node.get("property_votes", [])
    if votes:
        return votes[0].get("name", "") or ""
    return ""


def is_same_entity(node_a: dict, node_b: dict) -> bool:
    """Determine if two nodes from different subsections represent the same entity.

    Rules:
    - Type must match exactly.
    - For State: case-insensitive exact name match.
    - For Entity: normalized name exact match OR one is substring of the other
      (e.g. "Client" ⊆ "POP3 Client").
    - For Message: normalized name exact match.
    - For Timer: normalized name exact match.
    - For Transition: id match OR (name match + same source section).
    - For Parameter/Constraint/Requirement: normalized name + source match
      (these are more context-dependent, so be stricter).
    """
    if node_a["type"] != node_b["type"]:
        return False

    ntype = node_a["type"]
    name_a = normalize_name(_get_node_name(node_a))
    name_b = normalize_name(_get_node_name(node_b))

    if not name_a or not name_b:
        return False

    if ntype in ("State", "Message", "Timer"):
        # Exact match after normalization
        return name_a == name_b

    elif ntype == "Entity":
        # Exact match OR substring relationship
        if name_a == name_b:
            return True
        if name_a in name_b or name_b in name_a:
            return True
        # Also handle "POP3 Client" vs "Client" where one has protocol prefix
        # Already covered by substring check above
        return False

    elif ntype == "Transition":
        # Transitions are inherently context-dependent — the same name (e.g. "active OPEN")
        # can appear from different source states in different subsections.
        # NEVER merge transitions in the node dedup stage; they will be handled
        # in the post-state-merge transition dedup (step 6).
        return False

    elif ntype in ("Parameter", "Constraint", "Requirement"):
        # Context-dependent: name match alone is insufficient
        # Parameter: same name + same parent message (if known)
        # Constraint: same name
        # Requirement: same id or same text prefix
        if ntype == "Requirement":
            props_a = node_a.get("properties") or (node_a.get("property_votes", [{}])[0])
            props_b = node_b.get("properties") or (node_b.get("property_votes", [{}])[0])
            id_a = normalize_name(props_a.get("id", ""))
            id_b = normalize_name(props_b.get("id", ""))
            if id_a and id_b and id_a == id_b:
                return True
        return name_a == name_b

    else:
        return name_a == name_b


# ============================================================================
# 3. NODE DEDUPLICATION
# ============================================================================

def deduplicate_nodes(subgraphs: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Merge duplicate nodes across subsections into global unique nodes.

    Returns:
        (global_nodes, id_mapping)
        - global_nodes: list of unique merged node dicts with global IDs (g1, g2, ...)
        - id_mapping: {subsection_tag__local_id → global_id}
    """
    # Group candidate nodes by type for efficient comparison
    global_nodes: list[dict] = []           # merged nodes with global IDs
    # Track which global node each local node maps to
    # Key: "{section_tag}__{local_id}"
    id_mapping: dict[str, str] = {}

    for sg in subgraphs:
        section_tag = sg["section_tag"]
        for local_node in sg["extracted"]["nodes"]:
            local_id = local_node["id"]
            mapping_key = f"{section_tag}__{local_id}"

            # Try to find a matching global node
            matched_global_idx = None
            for gi, global_node in enumerate(global_nodes):
                if is_same_entity(local_node, global_node):
                    matched_global_idx = gi
                    break

            if matched_global_idx is not None:
                # Merge into existing global node
                global_node = global_nodes[matched_global_idx]
                global_node["sources"].append(section_tag)
                global_node["property_votes"].append(local_node.get("properties", {}))
                id_mapping[mapping_key] = global_node["id"]
            else:
                # Create new global node
                gid = f"g{len(global_nodes) + 1}"
                merged = {
                    "id": gid,
                    "type": local_node["type"],
                    "sources": [section_tag],
                    "property_votes": [local_node.get("properties", {})],
                }
                global_nodes.append(merged)
                id_mapping[mapping_key] = gid

    return global_nodes, id_mapping


# ============================================================================
# 4. PROPERTY RECONCILIATION
# ============================================================================

def _is_authoritative_source(section_tag: str) -> bool:
    """Check if a section is the state machine overview (authoritative for bool props)."""
    normalized = normalize_name(section_tag)
    return any(kw in normalized for kw in AUTHORITATIVE_STATE_SECTION_KEYWORDS)


def reconcile_properties(merged_node: dict) -> dict:
    """Reconcile conflicting properties from multiple subsections into one.

    Per-property-type rules:
    - Boolean (is_initial, is_final): majority vote, 2x weight for authoritative sources,
      ties → False (conservative).
    - String descriptions: longest non-empty string.
    - Numeric timeout: parse and compare; numeric beats symbolic ("2*MSL");
      if both numeric, take the longer (safety margin).
    - Entity names: most specific variant (longest, protocol-prefixed).
    - Lists: union of all non-empty list values.
    """
    ntype = merged_node["type"]
    votes = merged_node["property_votes"]
    sources = merged_node["sources"]
    ontology = NODE_ONTOLOGY.get(ntype, {})

    reconciled = {}

    for prop_name in ontology:
        # Collect all values for this property, weighted by authority
        values = []
        for i, vote in enumerate(votes):
            val = vote.get(prop_name)
            source = sources[i] if i < len(sources) else ""
            weight = 2 if _is_authoritative_source(source) else 1
            if val is not None:
                values.append((val, weight, source))

        if not values:
            reconciled[prop_name] = None
            continue

        # Determine the "type" of this property based on ontology description
        prop_desc = ontology.get(prop_name, "")

        if "true/false" in prop_desc or "是否为" in prop_desc:
            # Boolean property
            true_weight = sum(w for v, w, _ in values if v is True)
            false_weight = sum(w for v, w, _ in values if v is False)
            auth_true = sum(w for v, w, s in values if v is True and _is_authoritative_source(s))

            if prop_name == "is_initial":
                # is_initial: authoritative section is determinative.
                # Only one state should be initial — the state machine overview declares it.
                # If authoritative source says True, that overrides all others.
                if auth_true > 0:
                    reconciled[prop_name] = True
                else:
                    reconciled[prop_name] = true_weight > false_weight
            else:
                # is_final and other booleans: weighted majority, but authoritative
                # sources can break ties.
                if true_weight > false_weight:
                    reconciled[prop_name] = True
                elif true_weight < false_weight:
                    reconciled[prop_name] = False
                else:
                    # Tie — authoritative source breaks it
                    reconciled[prop_name] = auth_true > 0

        elif "ms" in prop_desc or "时长" in prop_desc or "持续时间" in prop_desc:
            # Numeric/timeout property — prefer explicit numbers
            numeric_vals = []
            for v, w, s in values:
                if isinstance(v, (int, float)):
                    numeric_vals.append((float(v), w))
                elif isinstance(v, str):
                    try:
                        numeric_vals.append((float(v), w))
                    except ValueError:
                        pass  # symbolic like "2*MSL", skip
            if numeric_vals:
                # Take the longest (safety margin)
                numeric_vals.sort(key=lambda x: x[1], reverse=True)  # highest weight first
                reconciled[prop_name] = max(nv[0] for nv in numeric_vals)
            else:
                # No numeric value, use the most authoritative string
                values.sort(key=lambda x: x[1], reverse=True)
                reconciled[prop_name] = values[0][0]

        elif prop_name == "name" and ntype == "Entity":
            # Entity name: prefer the most specific variant (longest, protocol-prefixed)
            # Weight by: length bonus for protocol-prefixed names
            def _entity_name_score(v: str) -> int:
                score = len(str(v))
                # Bonus for containing protocol name-like prefix (uppercase word)
                if re.search(r'[A-Z]{2,}', str(v)):
                    score += 10
                return score

            best = max(values, key=lambda x: _entity_name_score(x[0]))
            reconciled[prop_name] = best[0]

        elif prop_name in ("description", "text", "name", "id", "expression"):
            # String property: longest non-empty (most detailed)
            str_vals = [(str(v), w) for v, w, _ in values if v is not None and str(v).strip()]
            if str_vals:
                str_vals.sort(key=lambda x: (x[1], len(x[0])), reverse=True)
                reconciled[prop_name] = str_vals[0][0]
            else:
                reconciled[prop_name] = None

        elif isinstance(values[0][0], list):
            # List property: union of all non-empty lists
            merged_list = []
            seen = set()
            for v, w, _ in values:
                if isinstance(v, list):
                    for item in v:
                        if str(item) not in seen:
                            seen.add(str(item))
                            merged_list.append(item)
            reconciled[prop_name] = merged_list if merged_list else None

        else:
            # Default: highest-weight value
            values.sort(key=lambda x: x[1], reverse=True)
            reconciled[prop_name] = values[0][0]

    return reconciled


def reconcile_all(global_nodes: list[dict]) -> list[dict]:
    """Apply property reconciliation to all merged nodes."""
    result = []
    for node in global_nodes:
        props = reconcile_properties(node)
        result.append({
            "id": node["id"],
            "type": node["type"],
            "sources": node["sources"],
            "properties": props,
        })
    return result


# ============================================================================
# 5. RELATION REWRITING
# ============================================================================

def rewrite_relations(subgraphs: list[dict], id_mapping: dict[str, str]) -> list[dict]:
    """Rewrite local relation IDs to global IDs and deduplicate identical edges.

    Args:
        subgraphs: Original per-subsection subgraphs.
        id_mapping: {section_tag__local_id → global_id}

    Returns:
        List of unique global relations with global IDs.
    """
    global_relations: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()  # (type, from_gid, to_gid)

    for sg in subgraphs:
        section_tag = sg["section_tag"]
        for rel in sg["extracted"].get("relations", []):
            # Map local IDs to global IDs
            from_key = f"{section_tag}__{rel['from']}"
            to_key = f"{section_tag}__{rel['to']}"

            from_gid = id_mapping.get(from_key)
            to_gid = id_mapping.get(to_key)

            if from_gid is None or to_gid is None:
                # Source or target node wasn't extracted in this subgraph
                continue

            rel_type = rel["type"]

            # Validate relation type
            if rel_type not in VALID_RELATION_TYPES:
                continue

            edge_key = (rel_type, from_gid, to_gid)

            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                global_relations.append({
                    "id": f"gr{len(global_relations) + 1}",
                    "type": rel_type,
                    "from": from_gid,
                    "to": to_gid,
                    "sources": [section_tag],
                    "properties": rel.get("properties", {}),
                })
            else:
                # Add source to existing relation
                for gr in global_relations:
                    if (gr["type"], gr["from"], gr["to"]) == edge_key:
                        if section_tag not in gr["sources"]:
                            gr["sources"].append(section_tag)
                        break

    return global_relations


# ============================================================================
# 6. TRANSITION DEDUPLICATION (POST STATE-MERGE)
# ============================================================================

def deduplicate_transitions(
    global_nodes: list[dict],
    global_relations: list[dict],
) -> list[dict]:
    """After state merging, deduplicate transitions that became semantically identical.

    Two transitions are duplicates if they connect the same (from_state, to_state)
    with similar trigger or action descriptions.

    This is a post-merge dedup — transitions that spanned different local state
    IDs now point to the same global state IDs after node deduplication.
    """
    # Build lookup: global_id → node
    node_by_id = {n["id"]: n for n in global_nodes}

    # Find transition nodes
    transitions = [n for n in global_nodes if n["type"] == "Transition"]

    # Build state machine edges from transitions + OUTGOING/TO_STATE relations
    # First, build the transition → from_state / to_state mapping
    transition_from: dict[str, str] = {}  # transition_gid → from_state_gid
    transition_to: dict[str, str] = {}    # transition_gid → to_state_gid

    for rel in global_relations:
        if rel["type"] == "OUTGOING":
            # from=State, to=Transition
            transition_to_check = node_by_id.get(rel["to"])
            if transition_to_check and transition_to_check["type"] == "Transition":
                transition_from[rel["to"]] = rel["from"]
        elif rel["type"] == "TO_STATE":
            # from=Transition, to=State
            transition_to_check = node_by_id.get(rel["from"])
            if transition_to_check and transition_to_check["type"] == "Transition":
                transition_to[rel["from"]] = rel["to"]

    # Group transitions by (from_state, to_state)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for t in transitions:
        tid = t["id"]
        from_s = transition_from.get(tid)
        to_s = transition_to.get(tid)
        if from_s and to_s:
            groups[(from_s, to_s)].append(t)

    # Dedup within each group
    deduped = []
    removed_ids = set()

    for (from_s, to_s), t_nodes in groups.items():
        if len(t_nodes) == 1:
            deduped.append(t_nodes[0])
        else:
            # Keep the one with most detailed description
            best = max(t_nodes, key=lambda t: len(str(t["properties"].get("description", ""))))
            deduped.append(best)
            for t in t_nodes:
                if t["id"] != best["id"]:
                    removed_ids.add(t["id"])

    # Remove duplicate transitions from global_nodes
    kept_nodes = [n for n in global_nodes if n["id"] not in removed_ids]

    # Also remove relations that reference removed transitions
    kept_relations = [
        r for r in global_relations
        if r["from"] not in removed_ids and r["to"] not in removed_ids
    ]

    return kept_nodes, kept_relations, len(removed_ids)


# ============================================================================
# 7. STATE MACHINE RECONSTRUCTION
# ============================================================================

# Generic placeholder patterns that should NOT be used as event/action text
_GENERIC_PATTERNS = [
    r"^tcp\s*segment$", r"^incoming\s*(tcp\s*)?segment$", r"^segment$",
    r"^message$", r"^packet$", r"^data$", r"^datagram$",
    r"^tcp\s+segment$", r"^incoming\s+message$",
]


def _is_generic_text(text: str) -> bool:
    """Check if text is a generic placeholder, not a specific event/action."""
    if not text or not text.strip():
        return True
    clean = text.strip().lower()
    for pat in _GENERIC_PATTERNS:
        if re.match(pat, clean):
            return True
    # Also flag very short generic names
    if clean in ("tcp", "udp", "ip", "ack", "syn", "fin", "rst"):
        return False  # these are specific protocol elements
    return False


def extract_action_from_transition(
    t_node: dict,
    global_relations: list[dict],
    node_by_id: dict,
) -> str:
    """Extract the action description for a transition.

    Priority:
    1. GENERATES_ACTION → Message name (if specific, not generic)
    2. Transition description (if descriptive enough)
    3. Transition name
    """
    desc = t_node["properties"].get("description", "")
    name = t_node["properties"].get("name", "")

    # Look for generated action messages
    action_messages = []
    for rel in global_relations:
        if rel["type"] == "GENERATES_ACTION" and rel["from"] == t_node["id"]:
            msg_node = node_by_id.get(rel["to"])
            if msg_node:
                msg_name = msg_node["properties"].get("name", "")
                if not _is_generic_text(msg_name):
                    action_messages.append(msg_name)

    if action_messages:
        return "; ".join(action_messages)
    if desc and len(desc) > 5:
        return desc
    return name or ""


def extract_event_from_transition(
    t_node: dict,
    global_relations: list[dict],
    node_by_id: dict,
) -> str:
    """Extract the trigger event for a transition.

    Priority:
    1. TRIGGERS Message name (if specific, not generic)
    2. Transition description (if name is auto-generated "X_to_Y" pattern)
    3. Transition name (if not auto-generated)
    4. Transition description (truncated fallback)
    """
    # Look for TRIGGERS relations (Message → Transition)
    for rel in global_relations:
        if rel["type"] == "TRIGGERS" and rel["to"] == t_node["id"]:
            msg_node = node_by_id.get(rel["from"])
            if msg_node:
                msg_name = msg_node["properties"].get("name", "")
                if not _is_generic_text(msg_name):
                    return msg_name

    name = t_node["properties"].get("name", "")
    desc = t_node["properties"].get("description", "")

    # Detect auto-generated names like "X_to_Y" or "X to Y"
    is_auto_name = bool(re.match(r"^\w+\s*(_to_|to|->|→)\s*\w+", name, re.IGNORECASE))

    if is_auto_name and desc and len(desc) > 10:
        # Extract key event phrase from description
        # "Upon receiving a valid ACK segment..." → "receive ACK"
        # "If a FIN segment is received..." → "receive FIN"
        # "When the acknowledgment of our FIN is received..." → "receive ACK of FIN"
        return _extract_event_phrase(desc)

    if name and not _is_generic_text(name):
        return name
    if desc:
        return _extract_event_phrase(desc) if len(desc) > 80 else desc[:80]
    return ""


def _extract_event_phrase(desc: str) -> str:
    """Extract a concise event phrase from a longer description.

    "Upon receiving a valid ACK segment where SND.UNA < SEG.ACK..." → "receive ACK"
    "If a FIN segment is received in FIN-WAIT-1 state..." → "receive FIN"
    "When the acknowledgment of our FIN is received..." → "receive ACK of FIN"
    """
    # Try common event description patterns
    patterns = [
        # "upon receiving X" / "upon receipt of X"
        r"(?:upon|on|after)\s+(?:receiving|receipt\s+of|sending)\s+(?:a\s+|an\s+|the\s+)?(.+?)(?:\s*,|\s+segment|\s+state|\s+and|\s+where|\s+while|\.|$)",
        # "If X is received" / "When X is received"
        r"(?:if|when)\s+(?:a\s+|an\s+|the\s+)?(.+?)\s+(?:segment\s+)?(?:is|are)\s+(?:received|sent|set)",
        # "X received" / "X sent" (simple)
        r"(?:receiving|sending|received|sent)\s+(?:a\s+|an\s+|the\s+)?(.+?)(?:\s*,|\s+segment|\s+state|\s+and|\s+where|\.|$)",
        # "timeout of X"
        r"(?:timeout|timer)\s+(?:of|after)\s+(.+?)(?:\s*,|\.|$)",
        # "user calls X"
        r"(?:user|application|local\s+user)\s+(?:calls|initiates?)\s+(.+?)(?:\s*,|\.|$)",
    ]

    desc_lower = desc.lower().strip()

    for pat in patterns:
        m = re.search(pat, desc_lower)
        if m:
            phrase = m.group(1).strip().rstrip(".,; ")
            # Clean up: remove trailing qualifiers
            phrase = re.sub(r"\s+in\s+\S+\s+state.*$", "", phrase)
            phrase = re.sub(r"\s+where\s+.*$", "", phrase)
            if 2 <= len(phrase) <= 60:
                return phrase

    # Fallback: return first sentence, truncated
    first_sent = desc_lower.split(".")[0].strip()
    return first_sent[:80] if first_sent else desc_lower[:80]


def reconstruct_state_machine(
    global_nodes: list[dict],
    global_relations: list[dict],
) -> dict:
    """Build PSMBench-compatible state machine from fused KG.

    Returns:
        {"states": [...], "initial_state": "...", "final_states": [...], "transitions": [...]}
    """
    node_by_id = {n["id"]: n for n in global_nodes}

    # Collect states
    states = [n for n in global_nodes if n["type"] == "State"]
    state_names = [s["properties"]["name"] for s in states]

    # Determine initial state
    initial_candidates = [s for s in states if s["properties"].get("is_initial")]
    if len(initial_candidates) == 1:
        initial_state = initial_candidates[0]["properties"]["name"]
    elif len(initial_candidates) > 1:
        # Pick the one with the most authoritative source
        best = max(initial_candidates, key=lambda s: len(s.get("sources", [])))
        initial_state = best["properties"]["name"]
    else:
        initial_state = state_names[0] if state_names else ""

    # Determine final states
    final_states = [
        s["properties"]["name"]
        for s in states
        if s["properties"].get("is_final")
    ]

    # Build transitions
    # Map: transition_gid → (from_state, to_state)
    transition_from: dict[str, str] = {}
    transition_to: dict[str, str] = {}

    for rel in global_relations:
        if rel["type"] == "OUTGOING":
            from_node = node_by_id.get(rel["from"])
            to_node = node_by_id.get(rel["to"])
            if from_node and to_node and from_node["type"] == "State" and to_node["type"] == "Transition":
                transition_from[rel["to"]] = from_node["properties"]["name"]
        elif rel["type"] == "TO_STATE":
            from_node = node_by_id.get(rel["from"])
            to_node = node_by_id.get(rel["to"])
            if from_node and to_node and from_node["type"] == "Transition" and to_node["type"] == "State":
                transition_to[rel["from"]] = to_node["properties"]["name"]

    # Infer missing TO_STATE from transition descriptions
    _STATE_NAME_SET = set(state_names)
    def _infer_target_state(transition_node, state_names_set):
        """Try to infer the target state from a transition's description."""
        desc = (transition_node.get("properties", {}).get("description", "") or "")
        name = (transition_node.get("properties", {}).get("name", "") or "")
        text = f"{name} {desc}".lower()
        # Try patterns like "to STATE", "enter STATE", "into STATE"
        for pattern in [r'\bto\s+([A-Z][A-Za-z_\-\s]+?)(?:\s|$|,|\.)',
                        r'\benter\s+([A-Z][A-Za-z_\-\s]+?)(?:\s|$|,|\.)',
                        r'\binto\s+([A-Z][A-Za-z_\-\s]+?)(?:\s|$|,|\.)',
                        r'\benter(?:s|ing)?\s+([A-Z][A-Za-z_\-\s]+?)(?:\s|$|,|\.)']:
            m = re.search(pattern, name + " " + desc)
            if m:
                candidate = m.group(1).strip().rstrip('.')
                # Check if this candidate matches any known state (case-insensitive)
                for sn in state_names_set:
                    if candidate.lower() == sn.lower():
                        return sn
                # Check if it's a substring of any state name
                for sn in state_names_set:
                    if candidate.lower() in sn.lower() or sn.lower() in candidate.lower():
                        return sn
        return None

    transitions = []
    for n in global_nodes:
        if n["type"] != "Transition":
            continue
        tid = n["id"]
        from_state = transition_from.get(tid)
        to_state = transition_to.get(tid)
        # Try to infer missing to_state
        if from_state and not to_state:
            inferred = _infer_target_state(n, _STATE_NAME_SET)
            if inferred:
                to_state = inferred
        if from_state and to_state:
            transitions.append({
                "from": from_state,
                "event": extract_event_from_transition(n, global_relations, node_by_id),
                "action": extract_action_from_transition(n, global_relations, node_by_id),
                "to": to_state,
            })

    return {
        "states": state_names,
        "initial_state": initial_state,
        "final_states": final_states,
        "transitions": transitions,
    }


# ============================================================================
# 8. GLOBAL CONSISTENCY CHECKS
# ============================================================================

def run_consistency_checks(
    state_machine: dict,
    global_nodes: list[dict],
    global_relations: list[dict],
) -> list[str]:
    """Run global consistency checks on the fused knowledge graph.

    Returns list of warning/error messages (empty list = all good).
    """
    issues = []
    states_set = set(state_machine["states"])
    initial = state_machine["initial_state"]
    finals = set(state_machine["final_states"])

    # 1. Dangling transitions
    for t in state_machine["transitions"]:
        if t["from"] not in states_set:
            issues.append(f"Dangling transition: from='{t['from']}' not in states list")
        if t["to"] not in states_set:
            issues.append(f"Dangling transition: to='{t['to']}' not in states list")

    # 2. Initial state exists
    if initial and initial not in states_set:
        issues.append(f"Initial state '{initial}' not in states list")
    if not initial:
        issues.append("No initial state identified")

    # 3. Orphan states (no incoming AND no outgoing transitions, except initial/final)
    has_incoming: dict[str, bool] = defaultdict(bool)
    has_outgoing: dict[str, bool] = defaultdict(bool)
    for t in state_machine["transitions"]:
        has_outgoing[t["from"]] = True
        has_incoming[t["to"]] = True

    for s in states_set:
        if s == initial or s in finals:
            continue  # initial may have no incoming; final may have no outgoing
        if not has_incoming[s] and not has_outgoing[s]:
            issues.append(f"Orphan state: '{s}' has no transitions")
        elif not has_incoming[s]:
            issues.append(f"Warning: state '{s}' has no incoming transitions (unreachable?)")
        elif not has_outgoing[s]:
            issues.append(f"Warning: state '{s}' has no outgoing transitions (dead end)")

    # 4. Unreachable states (DFS from initial)
    if initial:
        reachable = set()
        stack = [initial]
        while stack:
            s = stack.pop()
            if s in reachable:
                continue
            reachable.add(s)
            for t in state_machine["transitions"]:
                if t["from"] == s:
                    stack.append(t["to"])
        unreachable = states_set - reachable
        if unreachable:
            issues.append(f"Unreachable states from initial '{initial}': {unreachable}")

    # 5. Missing final state
    if not finals:
        issues.append("No final state identified")

    # 6. Node-relation consistency
    node_ids = {n["id"] for n in global_nodes}
    for rel in global_relations:
        if rel["from"] not in node_ids:
            issues.append(f"Relation {rel['id']} references missing source node {rel['from']}")
        if rel["to"] not in node_ids:
            issues.append(f"Relation {rel['id']} references missing target node {rel['to']}")

    return issues


# ============================================================================
# 9. MAIN FUSION PIPELINE
# ============================================================================

def _load_step1_state_hints(protocol: str) -> set[str]:
    """Load Step 1 output and extract which sections have state_enumeration blocks.

    Returns a set of normalized section tags that contain explicit state enumerations.
    These sections are considered HIGH CONFIDENCE sources for state nodes.
    """
    step1_path = os.path.join(RESULTS_DIR, "step1", f"step1_layered_{protocol}.json")

    if not os.path.exists(step1_path):
        # Fallback: try old flat path
        step1_path = os.path.join(RESULTS_DIR, f"step1_layered_{protocol}.json")
    if not os.path.exists(step1_path):
        return set()

    with open(step1_path, "r", encoding="utf-8") as f:
        step1_data = json.load(f)

    high_confidence_tags = set()
    for entry in step1_data:
        tag = entry.get("tag", entry.get("section_tag", ""))
        # Step 1 stores structured_blocks inside content_layers
        layers = entry.get("content_layers", entry)
        blocks = layers.get("structured_blocks", [])
        for b in blocks:
            if b.get("block_type") == "state_enumeration":
                high_confidence_tags.add(normalize_name(tag))
                break

    return high_confidence_tags


def _node_confidence(node: dict, high_confidence_tags: set[str]) -> int:
    """Compute confidence score for a node based on Step 1 hints.

    Returns 3 (high), 2 (medium), or 1 (low).
    - 3: Extracted from a subsection whose parent section has state_enumeration
    - 2: Section tag contains state machine keywords
    - 1: No special signal
    """
    sources = node.get("sources", [])
    for src in sources:
        src_norm = normalize_name(src)
        # Check if source matches or is a child of a high-confidence section
        for hc_tag in high_confidence_tags:
            if hc_tag in src_norm or src_norm.startswith(hc_tag):
                return 3
        if any(kw in src_norm for kw in ["state machine", "state diagram", "fsm", "automaton"]):
            return 2
    return 1


def _load_known_state_names(protocol: str) -> set[str]:
    """Load the set of state names detected by Step 1's state_enumeration.

    These are protocol states explicitly listed in the RFC. Any State node
    whose name is NOT in (or close to) this set is likely a mechanism sub-state
    rather than a protocol state machine state.
    """
    step1_path = os.path.join(RESULTS_DIR, "step1", f"step1_layered_{protocol}.json")
    if not os.path.exists(step1_path):
        step1_path = os.path.join(RESULTS_DIR, f"step1_layered_{protocol}.json")
    if not os.path.exists(step1_path):
        return set()

    with open(step1_path, "r", encoding="utf-8") as f:
        step1_data = json.load(f)

    known_states = set()
    for entry in step1_data:
        layers = entry.get("content_layers", entry)
        for b in layers.get("structured_blocks", []):
            if b.get("block_type") == "state_enumeration":
                for s in b.get("parsed", {}).get("states", []):
                    known_states.add(normalize_name(s))

    return known_states


def filter_by_confidence_and_topology(
    global_nodes: list[dict],
    global_relations: list[dict],
    state_machine: dict,
    high_confidence_tags: set[str],
    protocol: str = "",
    min_confidence: int = 2,
) -> tuple[list[dict], list[dict], dict]:
    """Post-fusion filtering (A+D)."""
    node_by_id = {n["id"]: n for n in global_nodes}
    state_names_before = len(state_machine["states"])
    known_state_names = _load_known_state_names(protocol) if protocol else set()
    if known_state_names:
        print(f"\n[A] Step 1 known state names: {sorted(known_state_names)[:15]}")

    # --- A: State name-based confidence filtering ---
    # Primary strategy: if Step 1 detected known state names, keep only states
    # whose names match (exact or fuzzy) those known names.
    # Secondary strategy (fallback): source-based confidence from Step 1 tags.
    confident_state_ids = set()
    states_filtered_out = []

    for n in global_nodes:
        if n["type"] == "State":
            state_name = normalize_name(n["properties"].get("name", ""))
            keep = False

            if known_state_names and state_name:
                # Primary: name matching against Step 1 detected states
                if state_name in known_state_names:
                    keep = True
                else:
                    for kn in known_state_names:
                        # Fuzzy: "syn-sent" should match "syn_sent", "syn sent"
                        sn = state_name.replace('-', ' ').replace('_', ' ')
                        kk = kn.replace('-', ' ').replace('_', ' ')
                        if sn == kk or sn in kk or kk in sn:
                            keep = True
                            break
            elif high_confidence_tags:
                # Fallback: source-based confidence (for protocols without
                # state_enumeration from Step 1, or when Step 1 data missing)
                keep = _node_confidence(n, high_confidence_tags) >= min_confidence
            else:
                # No Step 1 data at all — keep everything (filter by topology only)
                keep = True

            if keep:
                confident_state_ids.add(n["id"])
            else:
                states_filtered_out.append(n["properties"].get("name", "?"))

    if states_filtered_out:
        print(f"\n[A] Step 1 confidence filter (min={min_confidence}):")
        print(f"    Filtered out {len(states_filtered_out)} low-confidence states")
        if len(states_filtered_out) <= 20:
            print(f"    Removed: {states_filtered_out}")

    # --- D: Topological reachability ---
    # Build adjacency from transitions
    outgoing: dict[str, set[str]] = defaultdict(set)  # state_name → {target_state_names}
    for rel in global_relations:
        if rel["type"] == "OUTGOING":
            from_node = node_by_id.get(rel["from"])
            to_trans = node_by_id.get(rel["to"])
            if from_node and to_trans and from_node["type"] == "State":
                from_name = from_node["properties"]["name"]
                # Find TO_STATE for this transition
                for rel2 in global_relations:
                    if rel2["type"] == "TO_STATE" and rel2["from"] == rel["to"]:
                        to_node = node_by_id.get(rel2["to"])
                        if to_node and to_node["type"] == "State":
                            outgoing[from_name].add(to_node["properties"]["name"])

    # BFS from initial state
    initial = state_machine["initial_state"]
    reachable = set()
    if initial:
        queue = [initial]
        reachable.add(initial)
        while queue:
            cur = queue.pop(0)
            for nxt in outgoing.get(cur, set()):
                if nxt not in reachable:
                    reachable.add(nxt)
                    queue.append(nxt)

    unreachable = set(state_machine["states"]) - reachable
    if unreachable:
        print(f"\n[D] Topological reachability filter:")
        print(f"    Unreachable states: {len(unreachable)} removed")

    # Filter states to confident + reachable
    keep_states = {s for s in state_machine["states"]
                   if s in reachable and s not in states_filtered_out}

    # --- A2: Transition-level confidence filtering ---
    # Keep transitions that originate from subsections whose step1_hints
    # contained state_enumeration blocks, OR whose title contains state
    # machine keywords, OR which involve the initial state.
    # This is broader than source-keyword-only filtering.
    # The key insight: if a subsection had a state_enumeration (detected by
    # Step 1), its transition descriptions are more likely to be trustworthy.

    def _transition_section_is_state_machine(trans_node: dict) -> bool:
        """Check if any source subsection of this Transition looks like a
        state-machine-relevant section."""
        sources = trans_node.get("sources", [])
        for src in sources:
            src_lower = normalize_name(src)
            # Keyword match
            if any(kw in src_lower for kw in [
                "state machine", "state diagram", "fsm", "automaton",
                "establish", "clos", "open", "handshake", "timeout",
            ]):
                return True
            # Subsection numbers suggesting per-state or state-machine content
            # e.g., "3.10.7.3" (SYN-SENT STATE), "3.5" (establishing)
            if re.search(r'3\.(5|6|10)', src_lower):
                return True
        return False

    high_conf_trans_count = 0
    low_conf_trans_count = 0
    trans_filtered_out = 0
    kept_transitions = []

    for t in state_machine["transitions"]:
        t_from = t["from"]
        t_to = t["to"]
        is_high_conf = False

        for rel in global_relations:
            if rel["type"] != "OUTGOING":
                continue
            from_node = node_by_id.get(rel["from"])
            trans_node = node_by_id.get(rel["to"])
            if not from_node or not trans_node:
                continue
            if from_node.get("properties", {}).get("name") != t_from:
                continue
            for rel2 in global_relations:
                if rel2["type"] == "TO_STATE" and rel2["from"] == rel["to"]:
                    to_node = node_by_id.get(rel2["to"])
                    if to_node and to_node.get("properties", {}).get("name") == t_to:
                        if _transition_section_is_state_machine(trans_node):
                            is_high_conf = True
                            break
            if is_high_conf:
                break

        if is_high_conf:
            high_conf_trans_count += 1
            kept_transitions.append(t)
        else:
            low_conf_trans_count += 1
            trans_filtered_out += 1

    if trans_filtered_out:
        print(f"\n[A2] Transition source filter:")
        print(f"    High-conf: {high_conf_trans_count}  |  Low-conf (filtered): {trans_filtered_out}")

    # Rebuild state_machine
    filtered_sm = {
        "states": [s for s in state_machine["states"] if s in keep_states],
        "initial_state": initial if initial in keep_states else "",
        "final_states": [s for s in state_machine["final_states"] if s in keep_states],
        "transitions": kept_transitions,
    }

    print(f"    States: {state_names_before} → {len(filtered_sm['states'])}")
    print(f"    Transitions: {len(state_machine['transitions'])} → {len(filtered_sm['transitions'])} (A2 filtered: {trans_filtered_out})")

    return global_nodes, global_relations, filtered_sm


def fuse_subgraphs(protocol: str) -> dict:
    """Main fusion pipeline: load → dedup → reconcile → rewrite → dedup trans → state machine.

    Returns the fused knowledge graph dict.
    """
    print(f"\n{'='*70}")
    print(f"Step 3: Cross-Section Subgraph Fusion — {protocol}")
    print(f"{'='*70}")

    # 0. Load Step 1 confidence hints
    high_confidence_tags = _load_step1_state_hints(protocol)
    if high_confidence_tags:
        print(f"\nStep 1 state_enumeration sections found: {len(high_confidence_tags)}")

    # 1. Load
    subgraphs = load_subgraphs(protocol)
    # Filter out entries with null extracted (e.g. JSON parse failures)
    subgraphs = [sg for sg in subgraphs if sg.get("extracted") is not None]
    print(f"\nLoaded {len(subgraphs)} subgraphs for {protocol}")

    total_local_nodes = sum(len(sg["extracted"]["nodes"]) for sg in subgraphs)
    total_local_relations = sum(len(sg["extracted"].get("relations", [])) for sg in subgraphs)
    print(f"  Local nodes: {total_local_nodes}  |  Local relations: {total_local_relations}")

    # 2-3. Deduplicate nodes
    global_merged, id_mapping = deduplicate_nodes(subgraphs)
    print(f"\n[1] Node deduplication: {total_local_nodes} local → {len(global_merged)} unique")

    # 4. Reconcile properties
    global_nodes = reconcile_all(global_merged)
    print(f"[2] Property reconciliation: complete")

    # Show dedup stats by type
    type_counts = Counter(n["type"] for n in global_nodes)
    print(f"    Global node types: {dict(type_counts)}")

    # 5. Rewrite relations
    global_relations = rewrite_relations(subgraphs, id_mapping)
    print(f"\n[3] Relation rewriting: {total_local_relations} local → {len(global_relations)} unique")

    # 6. Deduplicate transitions (post state-merge)
    global_nodes, global_relations, removed_trans = deduplicate_transitions(global_nodes, global_relations)
    if removed_trans > 0:
        print(f"[4] Transition dedup: removed {removed_trans} duplicate transitions")
    else:
        print(f"[4] Transition dedup: no duplicates found")

    # 7. Reconstruct state machine
    state_machine = reconstruct_state_machine(global_nodes, global_relations)
    print(f"\n[5] State machine reconstruction:")
    print(f"    States: {len(state_machine['states'])} → {state_machine['states'][:15]}{'...' if len(state_machine['states']) > 15 else ''}")
    print(f"    Initial: {state_machine['initial_state']}")
    print(f"    Final: {state_machine['final_states']}")
    print(f"    Transitions: {len(state_machine['transitions'])}")

    # 8. A+D Filtering: Step1 confidence + topological reachability
    if high_confidence_tags:
        global_nodes, global_relations, state_machine = filter_by_confidence_and_topology(
            global_nodes, global_relations, state_machine, high_confidence_tags, protocol
        )
    else:
        # Even without step1 tags, still apply topological reachability filter
        global_nodes, global_relations, state_machine = filter_by_confidence_and_topology(
            global_nodes, global_relations, state_machine, set(), protocol
        )

    # 9. Consistency checks
    issues = run_consistency_checks(state_machine, global_nodes, global_relations)
    print(f"\n[{8 if high_confidence_tags else 8}] Consistency checks: {len(issues)} issue(s)")
    for issue in issues[:10]:
        print(f"    {'ERROR' if 'ERROR' in issue or not issue.startswith('Warning') else 'WARNING'}: {issue}")
    if len(issues) > 10:
        print(f"    ... and {len(issues) - 10} more issues")

    # Assemble result
    result = {
        "protocol": protocol,
        "nodes": global_nodes,
        "relations": global_relations,
        "state_machine": state_machine,
        "consistency_issues": issues,
        "filtering": {
            "high_confidence_tags_count": len(high_confidence_tags),
            "method": "A (Step1 confidence) + D (topological reachability)",
        },
        "stats": {
            "subgraphs_in": len(subgraphs),
            "local_nodes_in": total_local_nodes,
            "global_nodes_out": len(global_nodes),
            "local_relations_in": total_local_relations,
            "global_relations_out": len(global_relations),
            "states": len(state_machine["states"]),
            "transitions": len(state_machine["transitions"]),
            "issues": len(issues),
        },
    }

    # Save
    out_path = os.path.join(RESULTS_DIR, f"step3_fused_{protocol}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved fused graph to: {out_path}")

    return result


# ============================================================================
# 10. CLI
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Step 3: Cross-Section Subgraph Fusion (Section 3.5)"
    )
    parser.add_argument(
        "--protocol", "-p",
        default="TCP",
        help="Protocol to fuse (default: TCP)"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Run on all available protocols"
    )
    args = parser.parse_args()

    if args.all:
        # Find all step2 output files
        import glob
        pattern = os.path.join(RESULTS_DIR, "step2_subgraphs_*.json")
        files = glob.glob(pattern)
        protocols = [
            os.path.basename(f).replace("step2_subgraphs_", "").replace(".json", "")
            for f in files
        ]
        print(f"Found {len(protocols)} protocols: {protocols}")
        for proto in protocols:
            try:
                fuse_subgraphs(proto)
            except Exception as e:
                print(f"  ERROR fusing {proto}: {e}")
    else:
        fuse_subgraphs(args.protocol)


if __name__ == "__main__":
    main()
