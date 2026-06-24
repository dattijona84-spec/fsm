"""
Step 2 (P0): Two-Stage Ontology-Constrained Mini-Subgraph Extraction

================================================================================
DESIGN — addresses the "precision vs recall" trade-off identified in progress.md §3.4
================================================================================

Phase 1 (Relaxed Extraction — pursue RECALL):
  - Simplified ontology: 4 core node types (State, Transition, Message, Timer)
  - Relaxed TO_STATE: SHOULD not MUST
  - Larger size limits: 3-35 entities, 3-40 relations
  - Goal: extract MORE candidate transitions (closer to B1's breadth)

Phase 2 (Rigorous Verification — ensure PRECISION):
  - Full 9-node + 18-relation ontology validation (reuse existing validators)
  - TO_STATE repair: regex inference + cross-node name matching
  - Invalid node/relation filtering
  - Goal: keep the precision advantage of ontology constraints

Expected gain: Trans-F1 +0.08-0.12 (improved recall without significant precision loss)
"""

import json
import os
import re
import sys
from typing import Any
from collections import Counter

# Import from existing step2 for ontology definitions and validation
from step2_mini_subgraph_extractor import (
    NODE_ONTOLOGY, VALID_NODE_TYPES,
    CORE_RELATIONS, INTERNAL_RELATIONS, TIMER_RELATIONS,
    ALL_RELATIONS, VALID_RELATION_TYPES, RELATION_BY_NAME,
    validate_subgraph, print_validation_report,
    _extract_json, _repair_json, _build_hints_for_subsection,
)


# ============================================================================
# PHASE 1: RELAXED ONTOLOGY — SIMPLIFIED SYSTEM PROMPT
# ============================================================================

# Phase 1 uses only 4 core node types (no Constraint, Entity, Requirement, etc.)
PHASE1_NODE_TYPES = {
    "State": NODE_ONTOLOGY["State"],
    "Transition": NODE_ONTOLOGY["Transition"],
    "Message": NODE_ONTOLOGY["Message"],
    "Timer": NODE_ONTOLOGY["Timer"],
}

# Phase 1 uses only essential relations
PHASE1_RELATIONS = [
    r for r in ALL_RELATIONS
    if r["name"] in {
        "OUTGOING", "TO_STATE", "TRIGGERS", "GENERATES_ACTION",
        "CONTAINS", "SENDS", "RECEIVES",
        "STARTS_TIMER", "TRIGGERS_ON_EXPIRE", "STOPS_TIMER",
        "FOLLOWS",
    }
]

# Phase 1 size limits — larger to encourage breadth
PHASE1_MIN_ENTITIES = 3
PHASE1_MAX_ENTITIES = 35
PHASE1_MIN_RELATIONS = 3
PHASE1_MAX_RELATIONS = 40


def build_phase1_system_prompt() -> str:
    """Build a RELAXED system prompt for Phase 1.

    Key differences from the strict prompt:
    - Only 4 core node types (no Constraint, Entity, Requirement, Parameter, Protocol)
    - Fewer relation types
    - TO_STATE is SHOULD not MUST (so LLM extracts transitions even when
      target state is unclear from the current subsection alone)
    - Larger size limits
    - Encourages broader extraction
    """

    node_lines = []
    for ntype, props in PHASE1_NODE_TYPES.items():
        node_lines.append(f"  {ntype}:")
        for pname, pdesc in props.items():
            node_lines.append(f"    - {pname}: {pdesc}")

    rel_lines = []
    for r in PHASE1_RELATIONS:
        rel_lines.append(f"    {r['name']}: {r['domain']} → {r['range']} — {r['description']}")

    prompt = f"""You are a network protocol knowledge engineer. Extract a KNOWLEDGE GRAPH SUBGRAPH from a single RFC section.

============================================================================
SIMPLIFIED DOMAIN ONTOLOGY
============================================================================

You should use the following node and relation types. You may also extract
other entity types if clearly present in the text, but prefer these:

--- Core Node Types ---
{chr(10).join(node_lines)}

--- Core Relation Types ---
{chr(10).join(rel_lines)}

============================================================================
EXTRACTION RULES
============================================================================

1. BE COMPREHENSIVE:
   - Extract ALL states, transitions, messages, and timers mentioned in the section.
   - Extract between {PHASE1_MIN_ENTITIES} and {PHASE1_MAX_ENTITIES} nodes.
   - Extract between {PHASE1_MIN_RELATIONS} and {PHASE1_MAX_RELATIONS} relations.
   - If the section is rich, extract generously — later verification will filter errors.
   - It is BETTER to over-extract and let verification clean up than to miss valid content.

2. TRANSITION EXTRACTION (IMPORTANT):
   - For every state change or event-response mentioned, create a Transition node.
   - The "description" MUST use SPECIFIC terminology from the RFC text.
   - GOOD: "receive SYN, ACK", "timeout after 2*MSL", "application CLOSE"
   - BAD: "TCP Segment", "Message", "Packet"
   - For EACH Transition, create an OUTGOING relation (State → Transition).
   - You SHOULD also create a TO_STATE relation (Transition → target State) when the
     target state is clear from the text. If the target is implied, try to infer it.

3. SOURCE BINDING:
   - Every node and relation MUST include a "source" field with the section tag.
   - Every node MUST have a unique "id" (e.g. "n1", "n2", ...).
   - Every relation MUST have "from" and "to" referencing node IDs.

4. EVIDENCE REQUIREMENT:
   - Extract entities and relations described in the section.
   - Use exact names, values, and descriptions from the RFC text.
   - Do NOT invent protocol states that are not mentioned.

5. LANGUAGE:
   - ALL property values MUST be in English.
   - Use EXACT terminology from the RFC text.
   - Keep descriptions CONCISE — one sentence max.

============================================================================
OUTPUT FORMAT
============================================================================

Output ONLY a valid JSON object — no explanation, no markdown fences:

{{
  "nodes": [
    {{
      "id": "n1",
      "type": "State",
      "source": "<section_tag>",
      "properties": {{
        "name": "LISTEN",
        "description": "...",
        "is_initial": false,
        "is_final": false
      }}
    }},
    {{
      "id": "n2",
      "type": "Transition",
      "source": "<section_tag>",
      "properties": {{
        "name": "receive SYN",
        "description": "transition from LISTEN to SYN-RECEIVED upon receiving SYN",
        "is_conditional": false
      }}
    }}
  ],
  "relations": [
    {{
      "id": "r1",
      "type": "OUTGOING",
      "from": "n1",
      "to": "n2",
      "source": "<section_tag>",
      "properties": {{}}
    }},
    {{
      "id": "r2",
      "type": "TO_STATE",
      "from": "n2",
      "to": "n3",
      "source": "<section_tag>",
      "properties": {{}}
    }}
  ]
}}

IMPORTANT: Output ONLY the JSON object. No text before or after."""

    return prompt


def build_phase1_user_prompt(
    section_tag: str,
    section_content: str,
    protocol: str = "",
    rfc: str = "",
    step1_hints: dict | None = None,
) -> str:
    """Build the Phase 1 user prompt — identical structure to original but
    with relaxed size targets."""

    max_content_chars = 15000
    content = section_content
    if len(content) > max_content_chars:
        half = max_content_chars // 2
        content = (
            content[:half]
            + f"\n\n... [{len(section_content) - max_content_chars} chars omitted] ...\n\n"
            + content[-half:]
        )

    hints_text = ""
    if step1_hints:
        hints_parts = []
        blocks = step1_hints.get("structured_blocks", [])
        for b in blocks:
            if b["block_type"] == "state_enumeration":
                states = b.get("parsed", {}).get("states", [])
                if states:
                    hints_parts.append(
                        f"  - Possible states mentioned: {', '.join(states[:15])}"
                    )
            elif b["block_type"] == "parameter_list":
                entries = b.get("parsed", {}).get("entries", [])
                if entries:
                    entry_names = [e.get("name", "?") for e in entries[:10]]
                    hints_parts.append(
                        f"  - Possible parameters/fields: {', '.join(entry_names)}"
                    )
            elif b["block_type"] == "table":
                headers = b.get("parsed", {}).get("headers", [])
                if headers:
                    hints_parts.append(
                        f"  - Table found with columns: {headers}"
                    )
            elif b["block_type"] == "field_format":
                hints_parts.append(
                    "  - Packet header format diagram detected"
                )
        timer_mentions = step1_hints.get("timer_mentions", [])
        if timer_mentions:
            timer_texts = [t.get("text", "") for t in timer_mentions[:5]]
            hints_parts.append(
                f"  - Timer mentions: {'; '.join(timer_texts)}"
            )
        if hints_parts:
            hints_text = (
                "\nPre-detected structured content (use as hints):\n"
                + "\n".join(hints_parts)
            )

    prompt = f"""Extract a knowledge graph subgraph from the following RFC section.
Be COMPREHENSIVE — extract ALL states, transitions, messages, and timers.

Protocol: {protocol or 'Unknown'}
RFC: {rfc or 'Unknown'}
Section: {section_tag}

================================================================================
SECTION CONTENT
================================================================================

{content}

================================================================================
TASK
================================================================================

Extract ALL entities (states, transitions, messages, timers) and their relations
from the section above. Extract GENEROUSLY — later verification will filter errors.

{hints_text}

Remember:
- Be comprehensive: extract {PHASE1_MIN_ENTITIES}-{PHASE1_MAX_ENTITIES} nodes.
- Include ALL transitions, even if the target state is implied rather than explicit.
- Output ONLY the JSON object."""

    return prompt


# ============================================================================
# PHASE 2: RIGOROUS VERIFICATION + TO_STATE REPAIR
# ============================================================================


def _normalize_name(s: str) -> str:
    """Normalize a state/transition name for fuzzy matching."""
    if not s:
        return ""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _infer_target_state_from_description(
    transition_desc: str, known_state_names: set[str]
) -> str | None:
    """Try to infer a target state name from the transition description.

    Uses regex patterns like "enter STATE", "→ STATE", "transition to STATE",
    "move to STATE", "go to STATE".
    """
    if not transition_desc:
        return None

    desc_lower = transition_desc.lower()

    # Pattern 1: "enter/enters/entering STATE"
    m = re.search(r"enter(?:s|ing)?\s+(?:the\s+)?([A-Z][A-Za-z0-9_-]+(?:\s*-\s*[A-Z][A-Za-z0-9_-]+)*)", transition_desc)
    if m:
        return m.group(1).strip()

    # Pattern 2: "transition(s) to STATE"
    m = re.search(r"transition(?:s|ing)?\s+(?:to|into)\s+(?:the\s+)?([A-Z][A-Za-z0-9_-]+(?:\s*-\s*[A-Z][A-Za-z0-9_-]+)*)", transition_desc)
    if m:
        return m.group(1).strip()

    # Pattern 3: "move(s) to STATE"
    m = re.search(r"move(?:s|ing)?\s+(?:to|into)\s+(?:the\s+)?([A-Z][A-Za-z0-9_-]+(?:\s*-\s*[A-Z][A-Za-z0-9_-]+)*)", transition_desc)
    if m:
        return m.group(1).strip()

    # Pattern 4: "go(es) to STATE"
    m = re.search(r"go(?:es|ing)?\s+(?:to|into)\s+(?:the\s+)?([A-Z][A-Za-z0-9_-]+(?:\s*-\s*[A-Z][A-Za-z0-9_-]+)*)", transition_desc)
    if m:
        return m.group(1).strip()

    # Pattern 5: "... → STATE ..." or "... to STATE ..." near end of description
    m = re.search(r"(?:→|->|to)\s+([A-Z][A-Za-z0-9_-]+(?:\s*-\s*[A-Z][A-Za-z0-9_-]+)*)\s*(?:$|[,;.])", transition_desc)
    if m:
        return m.group(1).strip()

    # Pattern 6: "from X to Y" — extract Y (use original case for proper noun matching)
    m = re.search(r"from\s+\S+\s+(?:to|→|->)\s+([A-Z][A-Za-z0-9_-]+(?:\s*-\s*[A-Z][A-Za-z0-9_-]+)*)", transition_desc)
    if m:
        return m.group(1).strip()

    # Pattern 7 (fallback on lowercase): "from X to Y" for descriptions that are all-lowercase
    m = re.search(r"from\s+\S+\s+(?:to|→|->)\s+([a-z][a-z0-9_-]+(?:\s*-\s*[a-z][a-z0-9_-]+)*)", desc_lower)
    if m:
        return m.group(1).strip()

    return None


def _fuzzy_match_state(candidate: str, known_states: set[str]) -> str | None:
    """Fuzzy match a candidate state name against known state names."""
    if not candidate or not known_states:
        return None

    cand_norm = _normalize_name(candidate)
    if not cand_norm:
        return None

    # Exact match after normalization
    for s in known_states:
        if _normalize_name(s) == cand_norm:
            return s

    # Substring match (e.g. "SYN_RECEIVED" contains "syn received")
    for s in known_states:
        s_norm = _normalize_name(s)
        if cand_norm in s_norm or s_norm in cand_norm:
            return s

    return None


def _repair_to_state(
    transition: dict,
    relations: list[dict],
    nodes: list[dict],
    node_id_to_idx: dict[str, int],
) -> tuple[list[dict], bool]:
    """Attempt to repair a missing TO_STATE for a transition.

    Returns (updated_relations, was_repaired).
    """
    trans_id = transition.get("id", "")
    trans_desc = transition.get("properties", {}).get("description", "")
    trans_name = transition.get("properties", {}).get("name", "")

    # Collect all known State node names
    state_names = {
        n["properties"].get("name", "")
        for n in nodes
        if n.get("type") == "State" and n["properties"].get("name")
    }

    # Strategy 1: Infer from transition description
    candidate = _infer_target_state_from_description(
        trans_desc + " " + trans_name, state_names
    )

    # Strategy 2: Look for State nodes where the description mentions
    # "enter <this state>" or "result: <this state>"
    if not candidate:
        for sname in state_names:
            sname_lower = sname.lower()
            if sname_lower in trans_desc.lower() or sname_lower in trans_name.lower():
                # Check that it's not the source state
                from_state = None
                for r in relations:
                    if r.get("type") == "OUTGOING" and r.get("to") == trans_id:
                        from_node = node_id_to_idx.get(r.get("from", ""))
                        if from_node is not None:
                            from_state = nodes[from_node].get("properties", {}).get("name", "")
                        break
                if from_state and _normalize_name(from_state) == _normalize_name(sname):
                    continue  # skip — this is the source state
                candidate = sname
                break

    if not candidate:
        return relations, False

    # Find or create the target State node
    matched = _fuzzy_match_state(candidate, state_names)
    target_id = None
    if matched:
        for n in nodes:
            if n.get("properties", {}).get("name") == matched:
                target_id = n["id"]
                break

    if not target_id:
        # Create a new State node for the candidate
        new_id = f"n{len(nodes) + 1}"
        nodes.append({
            "id": new_id,
            "type": "State",
            "source": transition.get("source", ""),
            "properties": {
                "name": candidate,
                "description": f"inferred from transition: {trans_desc[:100]}",
                "is_initial": False,
                "is_final": False,
            },
        })
        target_id = new_id

    # Create TO_STATE relation
    new_rel_id = f"r{len(relations) + 1}"
    relations.append({
        "id": new_rel_id,
        "type": "TO_STATE",
        "from": trans_id,
        "to": target_id,
        "source": transition.get("source", ""),
        "properties": {},
    })

    return relations, True


def verify_and_repair(
    phase1_output: dict, section_tag: str, do_repair: bool = True
) -> dict:
    """Phase 2: rigorous verification + repair.

    Args:
        phase1_output: Raw extracted subgraph from Phase 1.
        section_tag: Section identifier for logging.
        do_repair: Whether to attempt TO_STATE repair.

    Returns:
        {
            "extracted": cleaned subgraph (same format as original step2 output),
            "validation": validation report,
            "repair_stats": {"to_state_repaired": N, "nodes_added": M},
            "nodes_before": N,
            "nodes_after": N,
            "relations_before": N,
            "relations_after": N,
        }
    """
    nodes = list(phase1_output.get("nodes", []))
    relations = list(phase1_output.get("relations", []))
    nodes_before = len(nodes)
    relations_before = len(relations)
    repair_stats = {"to_state_repaired": 0, "nodes_added": 0}

    # --- Step 1: Remove invalid node types ---
    valid_nodes = []
    removed_node_ids = set()
    for node in nodes:
        ntype = node.get("type", "")
        if ntype in VALID_NODE_TYPES:
            valid_nodes.append(node)
        else:
            removed_node_ids.add(node.get("id", ""))
    nodes = valid_nodes

    # --- Step 2: Remove relations referencing removed nodes ---
    valid_relations = []
    node_ids = {n["id"] for n in nodes}
    for rel in relations:
        if rel.get("from") in removed_node_ids or rel.get("to") in removed_node_ids:
            continue
        if rel.get("from") not in node_ids or rel.get("to") not in node_ids:
            continue
        rtype = rel.get("type", "")
        if rtype not in VALID_RELATION_TYPES:
            continue
        valid_relations.append(rel)
    relations = valid_relations

    node_id_to_idx = {n["id"]: i for i, n in enumerate(nodes)}

    # --- Step 3: Repair missing TO_STATE ---
    if do_repair:
        # Find transitions that have OUTGOING but no TO_STATE
        transitions_with_outgoing = set()
        transitions_with_to_state = set()
        for rel in relations:
            if rel.get("type") == "OUTGOING":
                transitions_with_outgoing.add(rel.get("to"))
            elif rel.get("type") == "TO_STATE":
                transitions_with_to_state.add(rel.get("from"))

        missing_to_state = transitions_with_outgoing - transitions_with_to_state

        for tid in missing_to_state:
            trans_node = None
            for n in nodes:
                if n["id"] == tid and n["type"] == "Transition":
                    trans_node = n
                    break
            if trans_node is None:
                continue

            nodes_before_repair = len(nodes)
            relations, repaired = _repair_to_state(
                trans_node, relations, nodes, node_id_to_idx
            )
            if repaired:
                repair_stats["to_state_repaired"] += 1
                repair_stats["nodes_added"] += len(nodes) - nodes_before_repair
                # Update node_id_to_idx
                node_id_to_idx = {n["id"]: i for i, n in enumerate(nodes)}

    nodes_after = len(nodes)
    relations_after = len(relations)

    cleaned = {
        "nodes": nodes,
        "relations": relations,
    }

    # --- Step 4: Run full ontology validation ---
    validation = validate_subgraph(cleaned, section_tag)

    return {
        "extracted": cleaned,
        "validation": validation,
        "repair_stats": repair_stats,
        "nodes_before": nodes_before,
        "nodes_after": nodes_after,
        "relations_before": relations_before,
        "relations_after": relations_after,
    }


# ============================================================================
# ORCHESTRATOR: Two-stage extraction for a single section
# ============================================================================


def extract_two_stage(
    section_tag: str,
    section_content: str,
    protocol: str = "",
    rfc: str = "",
    step1_hints: dict | None = None,
    dry_run: bool = False,
    phase1_model: str = "deepseek-chat",
) -> dict:
    """Run Phase 1 (relaxed, free model) → Phase 2 (verification + repair) for one section.

    Phase 1 uses a fast/cheap model (deepseek-chat) since the simplified ontology
    (4 types) is simple enough for it. If chat fails or returns empty, retry with
    deepseek-v4-pro.

    Returns the same structure as extract_mini_subgraph() for compatibility.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    # --- Phase 1: Relaxed Extraction ---
    system_prompt_p1 = build_phase1_system_prompt()
    user_prompt_p1 = build_phase1_user_prompt(
        section_tag, section_content,
        protocol=protocol, rfc=rfc, step1_hints=step1_hints,
    )

    result = {
        "section_tag": section_tag,
        "prompt_length": len(user_prompt_p1),
        "extracted": None,
        "validation": None,
        "phase2": None,
        "error": None,
        "phase1_model_used": phase1_model,
    }

    if dry_run:
        result["system_prompt"] = system_prompt_p1[:500]
        result["user_prompt"] = user_prompt_p1[:500]
        return result

    # Phase 1: LLM call with retry fallback (chat → pro)
    from openai import OpenAI
    from exp1_kg.config import LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    msgs = [
        {"role": "system", "content": system_prompt_p1},
        {"role": "user", "content": user_prompt_p1},
    ]

    models_to_try = [
        (phase1_model, 8192),       # free/cheap model first
        ("deepseek-v4-pro", 16384), # fallback: pro if chat fails
    ]

    response = None
    phase1_output = None

    for model_name, max_tok in models_to_try:
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=msgs,
                temperature=LLM_TEMPERATURE,
                max_tokens=max_tok,
                timeout=120,
            )
            response = resp.choices[0].message.content
            result["phase1_model_used"] = model_name

            if not response or not response.strip():
                if model_name != models_to_try[-1][0]:
                    print(f"    (empty response from {model_name}, retrying with {models_to_try[1][0]}...)")
                    continue
                else:
                    result["error"] = "Phase 1: empty response from all models"
                    return result

            # Try to parse JSON
            try:
                phase1_output = _extract_json(response)
                break  # success — exit retry loop
            except Exception as parse_err:
                if model_name != models_to_try[-1][0]:
                    print(f"    (JSON parse failed with {model_name}, retrying with {models_to_try[1][0]}...)")
                    continue
                else:
                    result["error"] = f"Phase 1 JSON parse failed (both models): {parse_err}"
                    return result

        except Exception as e:
            if model_name != models_to_try[-1][0]:
                print(f"    (API error with {model_name}: {str(e)[:80]}, retrying...)")
                continue
            else:
                result["error"] = f"Phase 1 LLM call failed (both models): {e}"
                return result

    if phase1_output is None:
        result["error"] = "Phase 1: failed to produce output with all models"
        return result

    # --- Phase 2: Verification + Repair ---
    phase2_result = verify_and_repair(
        phase1_output, section_tag, do_repair=True
    )
    result["extracted"] = phase2_result["extracted"]
    result["validation"] = phase2_result["validation"]
    result["phase2"] = {
        "repair_stats": phase2_result["repair_stats"],
        "nodes_before": phase2_result["nodes_before"],
        "nodes_after": phase2_result["nodes_after"],
        "relations_before": phase2_result["relations_before"],
        "relations_after": phase2_result["relations_after"],
    }

    return result


# ============================================================================
# MAIN — Drop-in replacement for step2 main()
# ============================================================================


def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    from exp1_kg.config import PROTOCOLS, load_protocol_data
    from step1_layered_parser import _split_by_subsections

    proto = sys.argv[1] if len(sys.argv) > 1 else "TCP"
    dry_run = "--dry-run" in sys.argv

    print(f"{'='*70}")
    print(f"Step 2 (P0 Two-Stage): Relaxed Extraction → Rigorous Verification")
    print(f"Protocol: {proto}")
    print(f"{'='*70}")

    # Load data
    data = load_protocol_data(proto)
    segments = data["segments"]

    # Detect RFC number
    rfc = ""
    for seg in segments:
        m = re.search(r"[Rr][Ff][Cc]\s*(\d+)", seg.get("tag", "") + seg.get("content", "")[:500])
        if m:
            rfc = f"RFC{m.group(1)}"
            break

    # Build extraction units (same logic as original step2)
    _skip_tags = {
        "abstract", "table of contents", "toc", "references",
        "authors' addresses", "acknowledgements", "acknowledgments",
        "copyright", "disclaimer", "status of this memo",
        "index", "glossary", "appendices",
    }

    print(f"\nSplitting sections into subsections + detecting hints...")
    extraction_units = []

    for seg in segments:
        section_tag = seg.get("tag", "")
        tag_lower = section_tag.lower().strip()
        if any(skip in tag_lower for skip in _skip_tags):
            continue

        content = seg.get("content", "")
        subsections = _split_by_subsections(content)

        if len(subsections) < 2:
            if len(content) > 20000:
                continue
            hints = _build_hints_for_subsection(content)
            blocks = hints["structured_blocks"]
            has_content = any(
                b["block_type"] in ("state_enumeration", "parameter_list", "table")
                for b in blocks
            )
            if has_content or "state" in content.lower()[:2000]:
                extraction_units.append((section_tag, content, hints))
        else:
            for ss in subsections:
                sub_tag = f"{section_tag} > {ss['header']}"
                sub_content = ss["content"]
                if len(sub_content.strip()) < 100:
                    continue
                hints = _build_hints_for_subsection(sub_content)
                blocks = hints["structured_blocks"]
                has_hints = any(
                    b["block_type"] in ("state_enumeration", "parameter_list", "table")
                    for b in blocks
                )
                content_lower = sub_content[:3000].lower()
                _state_kw = {
                    "state", "transition", "connect", "handshake", "close",
                    "listen", "syn", "fin", "ack", "timeout", "timer", "rst",
                }
                has_state_kw = any(kw in content_lower for kw in _state_kw)
                if has_hints or has_state_kw:
                    extraction_units.append((sub_tag, sub_content, hints))

    print(f"Extraction units: {len(extraction_units)} (from {len(segments)} sections)")

    # Prioritize by relevance but extract ALL units (no arbitrary cap).
    # Phase 1 uses free API (deepseek-chat), so cost isn't a constraint.
    extraction_units.sort(key=lambda u: (
        # Tier 1: title keywords — state machine sections ALWAYS first
        any(kw in u[0].lower() for kw in [
            "state machine", "state diagram", "automaton",
            "transaction", "fsm", "finite state",
        ]),
        # Tier 2: Step 1 detected structures
        any(b["block_type"] == "state_enumeration" for b in u[2]["structured_blocks"]),
        any(b["block_type"] == "parameter_list" for b in u[2]["structured_blocks"]),
        any(b["block_type"] == "table" for b in u[2]["structured_blocks"]),
        # Tier 3: content length (longer = more potential content)
        len(u[1]),
    ), reverse=True)
    print(f"Processing ALL {len(extraction_units)} units (no cap — free API for Phase 1)")
    print(f"Estimated API calls: {len(extraction_units)} (Phase 1: deepseek-chat, free)")
    print(f"Top 5 units by priority:")
    for i, (tag, content, hints) in enumerate(extraction_units[:5]):
        block_types = [b["block_type"] for b in hints["structured_blocks"]]
        print(f"  [{i+1}] {tag[:80]} | {len(content)} chars | {block_types}")

    # Output path
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "exp1", "step2"
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"step2_two_stage_{proto}.json")

    all_results = []
    total_phase2_repairs = 0

    for i, (tag, content, hints) in enumerate(extraction_units):
        print(f"\n  [{i+1}/{len(extraction_units)}] {tag} ({len(content)} chars)")
        sys.stdout.flush()

        result = extract_two_stage(
            section_tag=tag,
            section_content=content,
            protocol=proto,
            rfc=rfc,
            step1_hints=hints,
            dry_run=dry_run,
        )

        if result["validation"]:
            print_validation_report(result["validation"], tag)
        if result.get("phase2"):
            p2 = result["phase2"]
            repairs = p2["repair_stats"]["to_state_repaired"]
            dropped = p2["nodes_before"] - p2["nodes_after"]
            if repairs or dropped:
                print(f"    P2: {repairs} TO_STATE repaired, {dropped} nodes filtered, "
                      f"rels {p2['relations_before']}→{p2['relations_after']}")
                total_phase2_repairs += repairs
        if result["error"]:
            print(f"  ERROR: {result['error'][:200]}")
        sys.stdout.flush()

        all_results.append(result)

        # Incremental save
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Aggregate stats
    total_nodes = sum(
        (r.get("validation") or {}).get("stats", {}).get("node_count", 0)
        for r in all_results
    )
    total_rels = sum(
        (r.get("validation") or {}).get("stats", {}).get("relation_count", 0)
        for r in all_results
    )
    valid_count = sum(
        1 for r in all_results if (r.get("validation") or {}).get("valid", False)
    )
    error_count = sum(1 for r in all_results if r.get("error"))

    print(f"\n{'='*70}")
    print(f"Aggregate: {total_nodes} nodes, {total_rels} relations across {len(all_results)} units")
    print(f"Valid: {valid_count}/{len(all_results)}  |  Errors: {error_count}")
    print(f"Total TO_STATE repairs: {total_phase2_repairs}")
    avg_nodes = total_nodes / max(1, len(all_results))
    avg_rels = total_rels / max(1, len(all_results))
    print(f"Average: {avg_nodes:.1f} nodes/unit, {avg_rels:.1f} relations/unit")


if __name__ == "__main__":
    main()
