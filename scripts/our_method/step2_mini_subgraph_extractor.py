"""
Step 2 (Section 3.4): Ontology-Constrained Mini-Subgraph Extraction

================================================================================
DESIGN
================================================================================

This module implements the core of "Our Method" — extracting a knowledge graph
subgraph from a SINGLE RFC section, constrained by a strict domain ontology.

Three key mechanisms (per Section 3.4):

1. PREDEFINED ONTOLOGY CONSTRAINTS
   - 9 node types with required properties (Table 1)
   - 9 core relation types (Table 2)
   - 5 protocol-internal relation types (Table 3)
   - 4 timer-lifecycle relation types (Table 4)
   - LLM is FORBIDDEN from inventing new types

2. MINI-GRAPH SIZE LIMITS & SOURCE BINDING
   - 3-15 entities, 3-20 relations per section
   - Every node/relation must be bound to source chapter/figure number

3. RULE-BASED VALIDATION
   - Regex + ontology checks to reject out-of-bound parameters
   - Node type whitelist enforcement
   - Relation type whitelist + domain/range checking
   - Required property validation

Input:  Enriched sections from Step 1 (step1_layered_parser.py output)
Output: Per-section mini-subgraphs with validated nodes and relations
"""

import json
import os
import re
import sys
from typing import Any
from collections import Counter

# ============================================================================
# COMPLETE DOMAIN ONTOLOGY (from schema.md)
# ============================================================================

# --- Node Types & Properties (Table 1) ---
# Each node type has: type_name -> {property_name: description}
NODE_ONTOLOGY: dict[str, dict[str, str]] = {
    "Protocol": {
        "name": "协议标准全称",
        "short_name": "协议简称",
        "version": "协议版本号",
        "layer": "OSI 层级",
        "description": "协议功能概述",
        "base_protocol": "承载/底层协议",
        "default_port": "默认端口号",
    },
    "State": {
        "name": "状态名称",
        "description": "状态功能描述",
        "is_initial": "是否为初始状态 (true/false)",
        "is_final": "是否为终止状态 (true/false)",
        "timeout": "最大停留时间 (ms)",
        "timeout_action": "超时后执行动作",
    },
    "Timer": {
        "name": "计时器名称",
        "description": "计时器功能描述",
        "duration": "持续时长",
        "type": "单次/周期类型 (single/periodic)",
        "reset_conditions": "重置条件列表",
        "start_condition": "启动条件",
        "expiration_behavior_type": "到期行为: abnormal_termination/normal_continue",
    },
    "Transition": {
        "id": "转移唯一标识 (e.g. T1, T2)",
        "name": "转移名称",
        "description": "转移描述",
        "priority": "优先级",
        "is_conditional": "是否条件转移 (true/false)",
        "invalid_triggers": "非法触发条件",
        "invalid_actions": "非法执行动作",
        "expected_error_handling": "错误处理预期",
    },
    "Message": {
        "name": "报文名称",
        "description": "报文功能描述",
        "message_type": "请求/响应/通知/错误 (request/response/notification/error)",
        "direction": "传输方向 (inbound/outbound/bidirectional)",
        "min_length": "最小长度 (字节)",
        "max_length": "最大长度 (字节)",
        "is_mandatory": "是否强制支持 (true/false)",
        "is_retransmittable": "是否可重传 (true/false)",
    },
    "Parameter": {
        "name": "字段名称",
        "offset": "偏移量 (位/字节)",
        "length": "字段长度",
        "data_type": "数据类型 (uint8/uint16/bytes/etc.)",
        "byte_order": "字节序 (big_endian/little_endian)",
        "value_range": "合法取值范围",
        "default_value": "默认值",
        "is_mandatory": "是否必填 (true/false)",
        "is_reserved": "是否保留字段 (true/false)",
        "description": "字段含义",
        "invalid_values": "非法取值",
        "boundary_values": "边界值",
        "malformed_values": "畸形/错误值",
    },
    "Constraint": {
        "id": "约束唯一标识",
        "name": "约束名称",
        "description": "约束描述",
        "type": "时间/逻辑/数值/拓扑约束 (temporal/logical/numeric/topological)",
        "expression": "约束表达式",
        "severity": "严重程度 (error/warning/info)",
        "failure_action": "违反后行为",
        "violation_scenarios": "违反场景",
        "expected_violation_response": "标准响应",
    },
    "Entity": {
        "name": "通信实体名称",
        "type": "物理/逻辑/软件实体 (physical/logical/software)",
        "role": "发起/响应/中继角色 (initiator/responder/relay)",
        "description": "实体功能",
        "supported_protocols": "支持协议列表",
    },
    "Requirement": {
        "id": "条文编号",
        "text": "条文原文",
        "source": "文档来源",
        "page": "页码",
        "level": "强制级别: MUST/SHALL/SHOULD/MAY",
    },
}

VALID_NODE_TYPES = set(NODE_ONTOLOGY.keys())

# --- Relation Types (Tables 2, 3, 4) ---
# Each relation: (name, domain_type, range_type, description)

CORE_RELATIONS: list[dict] = [
    {"name": "OUTGOING",          "domain": "State",      "range": "Transition", "description": "状态→出边转移"},
    {"name": "TO_STATE",          "domain": "Transition", "range": "State",      "description": "转移→目标状态"},
    {"name": "TRIGGERS",          "domain": "Message",    "range": "Transition", "description": "报文触发转移"},
    {"name": "GENERATES_ACTION",  "domain": "Transition", "range": "Message",    "description": "转移生成报文"},
    {"name": "GUARDS",            "domain": "Constraint", "range": "Transition", "description": "约束守卫转移"},
    {"name": "CONTAINS",          "domain": "Message",    "range": "Parameter",   "description": "报文包含字段"},
    {"name": "SENDS",             "domain": "Entity",     "range": "Message",    "description": "实体发送报文"},
    {"name": "RECEIVES",          "domain": "Entity",     "range": "Message",    "description": "实体接收报文"},
    {"name": "SPECIFIES",         "domain": "Requirement","range": "*",          "description": "条文定义元素(值域为任意节点)"},
]

INTERNAL_RELATIONS: list[dict] = [
    {"name": "INCLUDES",     "domain": "Protocol",   "range": "Protocol",   "description": "协议嵌套 (如 DoIP over TCP)"},
    {"name": "FOLLOWS",      "domain": "Message",    "range": "Message",    "description": "报文时序依赖"},
    {"name": "DEPENDS_ON",   "domain": "Transition", "range": "Transition", "description": "转移前置依赖"},
    {"name": "REFERENCES",   "domain": "Parameter",  "range": "Parameter",   "description": "字段关联约束"},
    {"name": "CONTAINS_SUB", "domain": "Parameter",  "range": "Parameter",   "description": "字段嵌套 (结构体/数组)"},
]

TIMER_RELATIONS: list[dict] = [
    {"name": "STARTS_TIMER",        "domain": "State",      "range": "Timer",     "description": "进入状态时启动计时器"},
    {"name": "TRIGGERS_ON_EXPIRE",  "domain": "Timer",      "range": "Transition","description": "计时器到期触发状态转移"},
    {"name": "STOPS_TIMER",         "domain": "Transition", "range": "Timer",     "description": "发生合法状态转移时中止计时器"},
    {"name": "RESETS_TIMER",        "domain": "Message",    "range": "Timer",     "description": "收到特定心跳/维持报文时重置计时器"},
]

ALL_RELATIONS = CORE_RELATIONS + INTERNAL_RELATIONS + TIMER_RELATIONS
VALID_RELATION_TYPES = {r["name"] for r in ALL_RELATIONS}
RELATION_BY_NAME = {r["name"]: r for r in ALL_RELATIONS}

# --- Size Constraints ---
MIN_ENTITIES = 3
MAX_ENTITIES = 35
MIN_RELATIONS = 3
MAX_RELATIONS = 40

# ============================================================================
# SYSTEM PROMPT
# ============================================================================

def build_system_prompt() -> str:
    """Build the system prompt with the complete domain ontology."""

    # Format node types
    node_lines = []
    for ntype, props in NODE_ONTOLOGY.items():
        node_lines.append(f"  {ntype}:")
        for pname, pdesc in props.items():
            node_lines.append(f"    - {pname}: {pdesc}")

    # Format relation types
    def _fmt_rels(rels, title):
        lines = [f"  {title}:"]
        for r in rels:
            lines.append(f"    {r['name']}: {r['domain']} → {r['range']} — {r['description']}")
        return lines

    rel_lines = []
    rel_lines.extend(_fmt_rels(CORE_RELATIONS, "核心逻辑关系"))
    rel_lines.extend(_fmt_rels(INTERNAL_RELATIONS, "协议内部逻辑关系"))
    rel_lines.extend(_fmt_rels(TIMER_RELATIONS, "计时器生命周期关系"))

    prompt = f"""You are a network protocol knowledge engineer. Extract a KNOWLEDGE GRAPH SUBGRAPH from a single RFC section.

============================================================================
DOMAIN ONTOLOGY — STRICTLY ENFORCED
============================================================================

You MUST ONLY use the following node types and relation types. You are FORBIDDEN
from inventing new types. If the section content does not support a node/relation
of an allowed type, simply do not extract it.

--- Node Types ---
{chr(10).join(node_lines)}

--- Relation Types ---
{chr(10).join(rel_lines)}

============================================================================
EXTRACTION RULES
============================================================================

1. ONTOLOGY CONSTRAINTS:
   - ALL nodes MUST have "type" set to one of the 9 allowed node types.
   - ALL relations MUST have "type" set to one of the 18 allowed relation types.
   - Each relation MUST respect domain/range: the "from" node must match the
     relation's domain type, the "to" node must match the relation's range type.
   - If you cannot determine a required property, set it to null — do NOT guess.

2. SIZE CONSTRAINTS:
   - Extract between {MIN_ENTITIES} and {MAX_ENTITIES} nodes (state-dense sections may need up to {MAX_ENTITIES}).
   - Extract between {MIN_RELATIONS} and {MAX_RELATIONS} relations.
   - If the section is rich, focus on the most important entities.
   - If the section has too little content, do NOT hallucinate — extract fewer.

3. SOURCE BINDING:
   - Every node and relation MUST include a "source" field with the section tag.
   - Every node MUST have a unique "id" (e.g. "n1", "n2", ...).
   - Every relation MUST have "from" and "to" referencing node IDs.

4. EVIDENCE REQUIREMENT:
   - Extract ONLY entities and relations explicitly described in the section.
   - Do NOT invent states, transitions, or parameters not present in the text.
   - Use exact names, values, and descriptions from the RFC text.

5. TRANSITION DESCRIPTION QUALITY (CRITICAL):
   - For Transition nodes, the "description" and "name" fields MUST describe the
     SPECIFIC triggering event or condition, NOT generic placeholder text.
   - NEVER use generic terms like "TCP Segment", "Incoming Segment", "Message",
     "Packet", or "Data" as transition descriptions. These are too vague.
   - Instead, infer the specific trigger from context. Examples of GOOD descriptions:
     "receive SYN, ACK", "send FIN", "timeout after 2*MSL", "receive RST",
     "application CLOSE", "receive ACK of FIN".
   - If the RFC text says "a connection progresses from LISTEN to SYN-RECEIVED
     upon receiving a SYN segment", the transition event should be "receive SYN",
     not "TCP Segment".
   - For TRIGGERS relations: the Message node should describe the SPECIFIC message
     (e.g. "SYN segment", "FIN segment", "RST segment"), not just "segment".

============================================================================
OUTPUT FORMAT
============================================================================

Output ONLY a valid JSON object — no explanation, no markdown fences:

{{
  "nodes": [
    {{
      "id": "n1",
      "type": "State",
      "source": "Section 3.3.2. State Machine Overview",
      "properties": {{
        "name": "LISTEN",
        "description": "waiting for a connection request from any remote TCP peer and port",
        "is_initial": false,
        "is_final": false
      }}
    }},
    {{
      "id": "n2",
      "type": "State",
      "source": "Section 3.3.2. State Machine Overview",
      "properties": {{
        "name": "SYN-RECEIVED",
        "description": "received SYN, sent SYN+ACK, awaiting ACK",
        "is_initial": false,
        "is_final": false
      }}
    }},
    {{
      "id": "n3",
      "type": "Transition",
      "source": "Section 3.3.2. State Machine Overview",
      "properties": {{
        "name": "receive SYN",
        "description": "transition from LISTEN to SYN-RECEIVED upon receiving a SYN segment",
        "priority": null,
        "is_conditional": false
      }}
    }}
  ],
  "relations": [
    {{
      "id": "r1",
      "type": "OUTGOING",
      "from": "n1",
      "to": "n3",
      "source": "Section 3.3.2. State Machine Overview",
      "properties": {{}}
    }},
    {{
      "id": "r2",
      "type": "TO_STATE",
      "from": "n3",
      "to": "n2",
      "source": "Section 3.3.2. State Machine Overview",
      "properties": {{}}
    }}
  ]
}}

IMPORTANT: Output ONLY the JSON object. No text before or after.

6. TRANSITION COMPLETENESS (CRITICAL — MOST COMMON EXTRACTION ERROR):
   - For EVERY Transition node, you MUST create BOTH:
     a) An OUTGOING relation: from the source State → to the Transition
     b) A TO_STATE relation: from the Transition → to the target State
   - The pair (OUTGOING, TO_STATE) is MANDATORY. A Transition without TO_STATE is INCOMPLETE.
   - If the text says "in state X, upon event E, enter state Y":
     * Create State node X, State node Y, Transition node T
     * OUTGOING: X → T
     * TO_STATE: T → Y
   - If the target state is implied but not explicitly named in this subsection,
     create a State node with the best name you can infer from the text.
   - Also create TRIGGERS relations (Message → Transition) and GENERATES_ACTION
     relations (Transition → Message) when the triggering event or resulting
     action is described.

7. LANGUAGE (CRITICAL):
   - ALL property values (name, description, event, action, etc.) MUST be in English.
   - Use the EXACT terminology from the RFC text — do NOT translate to Chinese or any other language.
   - Keep descriptions CONCISE — one sentence max, no more than 200 characters per description.
   - Chinese characters consume excessive tokens and may cause truncation."""
    return prompt


# ============================================================================
# USER PROMPT BUILDER
# ============================================================================

def build_user_prompt(
    section_tag: str,
    section_content: str,
    protocol: str = "",
    rfc: str = "",
    step1_hints: dict | None = None,
) -> str:
    """Build the user prompt for a single section, incorporating Step 1 hints.

    Args:
        section_tag: e.g. "Section 3.3.2. State Machine Overview"
        section_content: The raw text content of this section/subsection.
        protocol: Protocol name (e.g. "TCP").
        rfc: RFC identifier (e.g. "RFC9293").
        step1_hints: Pre-detected structured blocks from Step 1 layered parser.
                     Used as extraction hints (NOT as ground truth).
    """
    # Truncate very long sections to avoid exceeding context window
    # (162K char sections like TCP Section 3 should have been split by
    #  Step 1's subsection splitter already)
    max_content_chars = 15000
    content = section_content
    if len(content) > max_content_chars:
        # Keep beginning and end; middle often contains repetitive detail
        half = max_content_chars // 2
        content = content[:half] + f"\n\n... [{len(section_content) - max_content_chars} chars omitted] ...\n\n" + content[-half:]

    # Build hints from Step 1 output
    hints_text = ""
    if step1_hints:
        hints_parts = []
        blocks = step1_hints.get("structured_blocks", [])

        for b in blocks:
            if b["block_type"] == "state_enumeration":
                states = b.get("parsed", {}).get("states", [])
                if states:
                    hints_parts.append(f"  - Possible states mentioned: {', '.join(states[:10])}")
            elif b["block_type"] == "parameter_list":
                entries = b.get("parsed", {}).get("entries", [])
                if entries:
                    entry_names = [e.get("name", "?") for e in entries[:8]]
                    hints_parts.append(f"  - Possible parameters/fields: {', '.join(entry_names)}")
            elif b["block_type"] == "table":
                headers = b.get("parsed", {}).get("headers", [])
                if headers:
                    hints_parts.append(f"  - Table found with columns: {headers}")
            elif b["block_type"] == "field_format":
                hints_parts.append("  - Packet header format diagram detected")

        timer_mentions = step1_hints.get("timer_mentions", [])
        if timer_mentions:
            timer_texts = [t.get("text", "") for t in timer_mentions[:5]]
            hints_parts.append(f"  - Timer mentions: {'; '.join(timer_texts)}")

        if hints_parts:
            hints_text = "\nPre-detected structured content (use as hints, verify against text):\n" + "\n".join(hints_parts)

    prompt = f"""Extract a knowledge graph subgraph from the following RFC section.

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

Extract ALL entities (states, timers, transitions, messages, parameters, constraints,
entities, requirements) and their relations from the section above.

{hints_text}

Remember:
- Use ONLY the 9 allowed node types and 18 allowed relation types.
- Extract {MIN_ENTITIES}-{MAX_ENTITIES} nodes and {MIN_RELATIONS}-{MAX_RELATIONS} relations.
- Bind every element to source "{section_tag}".
- Output ONLY the JSON object."""

    return prompt


# ============================================================================
# VALIDATION ENGINE
# ============================================================================

def validate_subgraph(extracted: dict, section_tag: str) -> dict:
    """Validate extracted subgraph against ontology constraints.

    Returns a dict with:
      - "valid": bool
      - "errors": list of error messages
      - "warnings": list of warning messages
      - "stats": summary statistics
    """
    errors = []
    warnings = []
    nodes = extracted.get("nodes", [])
    relations = extracted.get("relations", [])

    # --- Node validations ---
    node_ids: set[str] = set()
    node_types_seen: Counter = Counter()

    # Normalize whitespace in section tag for fuzzy comparison
    _normalize = lambda s: re.sub(r"\s+", " ", s).strip()

    for i, node in enumerate(nodes):
        nid = node.get("id", f"<missing-id-{i}>")

        # Required fields
        if not node.get("id"):
            errors.append(f"Node [{i}]: missing 'id'")
        elif nid in node_ids:
            errors.append(f"Node '{nid}': duplicate id")
        else:
            node_ids.add(nid)

        ntype = node.get("type", "")
        if not ntype:
            errors.append(f"Node '{nid}': missing 'type'")
        elif ntype not in VALID_NODE_TYPES:
            errors.append(f"Node '{nid}': invalid type '{ntype}'. Allowed: {sorted(VALID_NODE_TYPES)}")
        else:
            node_types_seen[ntype] += 1

        if not node.get("source"):
            warnings.append(f"Node '{nid}': missing 'source' binding")
        elif _normalize(node["source"]) != _normalize(section_tag):
            warnings.append(f"Node '{nid}': source '{node['source']}' doesn't match section '{section_tag}'")

        # Check properties against ontology for this type
        if ntype in NODE_ONTOLOGY:
            props = node.get("properties", {})
            # Check for unknown property names
            allowed_props = set(NODE_ONTOLOGY[ntype].keys())
            for pname in props:
                if pname not in allowed_props:
                    warnings.append(f"Node '{nid}' (type={ntype}): unknown property '{pname}'. Allowed: {sorted(allowed_props)}")

    # --- Relation validations ---
    rel_ids: set[str] = set()
    rel_types_seen: Counter = Counter()

    for i, rel in enumerate(relations):
        rid = rel.get("id", f"<missing-rel-id-{i}>")

        if not rel.get("id"):
            errors.append(f"Relation [{i}]: missing 'id'")
        elif rid in rel_ids:
            errors.append(f"Relation '{rid}': duplicate id")
        else:
            rel_ids.add(rid)

        rtype = rel.get("type", "")
        if not rtype:
            errors.append(f"Relation '{rid}': missing 'type'")
        elif rtype not in VALID_RELATION_TYPES:
            errors.append(f"Relation '{rid}': invalid type '{rtype}'. Allowed: {sorted(VALID_RELATION_TYPES)}")
        else:
            rel_types_seen[rtype] += 1
            # Domain/range checking
            from_node = next((n for n in nodes if n.get("id") == rel.get("from")), None)
            to_node = next((n for n in nodes if n.get("id") == rel.get("to")), None)
            if from_node and to_node:
                rel_def = RELATION_BY_NAME.get(rtype)
                if rel_def:
                    expected_domain = rel_def["domain"]
                    expected_range = rel_def["range"]
                    if expected_domain != "*" and from_node["type"] != expected_domain:
                        warnings.append(
                            f"Relation '{rid}' ({rtype}): domain mismatch — "
                            f"expected {expected_domain}, got {from_node['type']} (node '{from_node['id']}')"
                        )
                    if expected_range != "*" and to_node["type"] != expected_range:
                        warnings.append(
                            f"Relation '{rid}' ({rtype}): range mismatch — "
                            f"expected {expected_range}, got {to_node['type']} (node '{to_node['id']}')"
                        )

        if not rel.get("from"):
            errors.append(f"Relation '{rid}': missing 'from'")
        elif rel["from"] not in node_ids:
            errors.append(f"Relation '{rid}': 'from' references unknown node '{rel['from']}'")

        if not rel.get("to"):
            errors.append(f"Relation '{rid}': missing 'to'")
        elif rel["to"] not in node_ids:
            errors.append(f"Relation '{rid}': 'to' references unknown node '{rel['to']}'")

        if not rel.get("source"):
            warnings.append(f"Relation '{rid}': missing 'source' binding")

    # --- Size constraint checks ---
    if len(nodes) < MIN_ENTITIES:
        warnings.append(f"Node count ({len(nodes)}) below minimum ({MIN_ENTITIES})")
    if len(nodes) > MAX_ENTITIES:
        errors.append(f"Node count ({len(nodes)}) exceeds maximum ({MAX_ENTITIES})")
    if len(relations) < MIN_RELATIONS:
        warnings.append(f"Relation count ({len(relations)}) below minimum ({MIN_RELATIONS})")
    if len(relations) > MAX_RELATIONS:
        errors.append(f"Relation count ({len(relations)}) exceeds maximum ({MAX_RELATIONS})")

    stats = {
        "node_count": len(nodes),
        "relation_count": len(relations),
        "node_types": dict(node_types_seen),
        "relation_types": dict(rel_types_seen),
        "error_count": len(errors),
        "warning_count": len(warnings),
    }

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def print_validation_report(validation: dict, section_tag: str):
    """Print a human-readable validation report."""
    s = validation["stats"]
    print(f"\n  [{section_tag}]")
    print(f"    Nodes: {s['node_count']} ({dict(s['node_types'])})")
    print(f"    Relations: {s['relation_count']} ({dict(s['relation_types'])})")
    print(f"    Valid: {validation['valid']}  |  Errors: {s['error_count']}  |  Warnings: {s['warning_count']}")

    if validation["errors"]:
        for e in validation["errors"][:5]:
            print(f"    ERROR: {e}")
        if len(validation["errors"]) > 5:
            print(f"    ... and {len(validation['errors']) - 5} more errors")

    if validation["warnings"]:
        for w in validation["warnings"][:3]:
            print(f"    WARNING: {w}")
        if len(validation["warnings"]) > 3:
            print(f"    ... and {len(validation['warnings']) - 3} more warnings")


# ============================================================================
# MAIN EXTRACTION FUNCTION
# ============================================================================

def extract_mini_subgraph(
    section_tag: str,
    section_content: str,
    protocol: str = "",
    rfc: str = "",
    step1_hints: dict | None = None,
    dry_run: bool = False,
) -> dict:
    """Extract a mini-subgraph from one section.

    Args:
        section_tag: Section identifier.
        section_content: Raw text content.
        protocol: Protocol name.
        rfc: RFC number.
        step1_hints: Pre-detected structured blocks from Step 1.
        dry_run: If True, return the prompt without calling LLM.

    Returns:
        {
            "section_tag": ...,
            "prompt": ... (always included for audit),
            "extracted": {...} or None,
            "validation": {...} or None,
            "error": "..." or None,
        }
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(
        section_tag, section_content,
        protocol=protocol, rfc=rfc, step1_hints=step1_hints,
    )

    result = {
        "section_tag": section_tag,
        "prompt_length": len(user_prompt),
        "extracted": None,
        "validation": None,
        "error": None,
    }

    if dry_run:
        result["system_prompt"] = system_prompt[:500]
        result["user_prompt"] = user_prompt[:500]
        return result

    # Call LLM — must use pro/reasoning model because the full ontology system
    # prompt requires strong instruction-following. Fast chat models return empty.
    try:
        from openai import OpenAI
        from exp1_kg.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE
        client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        resp = client.chat.completions.create(
            model=LLM_MODEL,    # deepseek-v4-pro — follows complex ontology constraints
            messages=msgs,
            temperature=LLM_TEMPERATURE,
            max_tokens=16384,
            timeout=120,
        )
        response = resp.choices[0].message.content
    except Exception as e:
        result["error"] = f"LLM call failed: {e}"
        return result

    # Extract JSON from response
    try:
        extracted = _extract_json(response)
    except Exception as e:
        result["error"] = f"JSON parse failed: {e}\nResponse preview: {response[:300]}"
        return result

    result["extracted"] = extracted

    # Validate
    validation = validate_subgraph(extracted, section_tag)
    result["validation"] = validation

    return result


def _repair_json(text: str) -> str:
    """Repair common LLM JSON formatting errors (missing commas, unclosed strings, unbalanced braces)."""
    lines = text.split("\n")
    repaired_lines = []

    # Characters that end a JSON value (string, object, array)
    _VALUE_END = {'"', '}', ']'}
    # Characters that can end a literal keyword (true, false, null)
    _KW_END = {'e', 'l', 'n'}

    def _next_nonempty(idx):
        for j in range(idx + 1, len(lines)):
            s = lines[j].strip()
            if s:
                return j, s
        return -1, ""

    for i, line in enumerate(lines):
        stripped = line.rstrip()
        if not stripped.strip():
            repaired_lines.append(stripped)
            continue

        # Fix unclosed strings: odd quote count + key-value pattern
        quote_count = stripped.count('"')
        if quote_count % 2 != 0:
            if '": "' in stripped or '":' in stripped:
                stripped = stripped + '"'

        # Check if comma needed before next non-empty content line
        next_idx, next_line = _next_nonempty(i)
        if next_idx > 0 and next_line:
            cur = stripped.rstrip()
            if (not cur.endswith(",") and
                not cur.endswith("{") and
                not cur.endswith("[") and
                not next_line.startswith("}") and
                not next_line.startswith("]")):

                last_char = cur[-1]
                first_char = next_line[0]

                # Current line ends a JSON value?
                ends_value = (last_char in _VALUE_END or
                             last_char.isdigit() or
                             last_char in _KW_END)

                # Next line starts a JSON value (string, object, array, number, keyword)?
                starts_value = (first_char in ('"', '{', '[') or
                               first_char.isdigit() or
                               first_char in ('t', 'f', 'n', 'T', 'F', 'N'))

                if ends_value and starts_value:
                    stripped = stripped + ","

        repaired_lines.append(stripped)

    text2 = "\n".join(repaired_lines)

    # Second pass: regex for patterns that span lines (use \s* for any indentation)
    # Missing comma after string value before next key/value
    text2 = re.sub(r'"\s*\n\s*"', '",\n    "', text2)
    # Missing comma after closing brace before next key/value
    text2 = re.sub(r'}\s*\n\s*"', '},\n    "', text2)
    # Missing comma after closing bracket before next key/value
    text2 = re.sub(r']\s*\n\s*"', '],\n    "', text2)
    # Missing comma after digit before next key
    text2 = re.sub(r'(\d)\s*\n\s*"', r'\1,\n    "', text2)
    # Missing comma after true/false/null before next key
    text2 = re.sub(r'(true|false|null)\s*\n\s*"', r'\1,\n    "', text2)
    # Missing comma between closing brace and opening brace
    text2 = re.sub(r'}\s*\n\s*\{', '},\n    {', text2)
    # Missing comma between closing bracket and opening brace
    text2 = re.sub(r']\s*\n\s*\{', '],\n    {', text2)
    # Missing comma after string/number/keyword before opening brace
    text2 = re.sub(r'(["\d]|[truefalsnul]+)\s*\n\s*\{', r'\1,\n    {', text2)

    # Third pass: structural repair — balance unmatched braces and brackets
    open_braces = text2.count('{')
    close_braces = text2.count('}')
    if open_braces > close_braces:
        text2 = text2.rstrip() + '\n' + '}' * (open_braces - close_braces)

    open_brackets = text2.count('[')
    close_brackets = text2.count(']')
    if open_brackets > close_brackets:
        # Insert missing ']' between the last object-closing '}' and the
        # remaining root-level closing braces. LLMs often produce:
        #   "source": "..."}}  ← closes last obj + root, forgot ]
        # Correct:     "...}" ] }  ← close obj, close array, close root
        missing = open_brackets - close_brackets
        stripped = text2.rstrip()
        # Count trailing } characters
        n_trailing = 0
        for ch in reversed(stripped):
            if ch == '}':
                n_trailing += 1
            else:
                break
        # Insert ']' after the first object-closing '}', before any root '}'
        if n_trailing >= 2:
            # First '}' closes the last element, remaining '}' close outer scopes
            # Insert missing ']' between them
            before = stripped[:len(stripped) - n_trailing + 1]  # ... first }
            after = stripped[len(stripped) - n_trailing + 1:]    # remaining }}...
            text2 = before + ']' * missing + after
        else:
            # Only one } or no trailing braces — just append
            text2 = stripped + ']' * missing

    # Remove trailing commas before } or ] (JSON spec violation)
    text2 = re.sub(r',\s*}', '}', text2)
    text2 = re.sub(r',\s*]', ']', text2)

    return text2


def _extract_json(response: str) -> dict:
    """Robust JSON extraction from LLM output with repair fallback."""
    # Try markdown fence
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            try:
                return json.loads(_repair_json(m.group(1)))
            except json.JSONDecodeError:
                pass  # fall through to next strategy

    # Try to find outermost { ... } using bracket counting (avoids greedy .* issues)
    start = response.find('{')
    if start >= 0:
        depth = 0
        for i in range(start, len(response)):
            if response[i] == '{':
                depth += 1
            elif response[i] == '}':
                depth -= 1
                if depth == 0:
                    candidate = response[start:i+1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        try:
                            return json.loads(_repair_json(candidate))
                        except json.JSONDecodeError:
                            pass
                    break

    # Fallback: try the whole response
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        try:
            return json.loads(_repair_json(response))
        except json.JSONDecodeError as e:
            # Save raw response for debugging
            import time
            debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "exp1", "_debug")
            os.makedirs(debug_dir, exist_ok=True)
            ts = int(time.time() * 1000)
            debug_path = os.path.join(debug_dir, f"json_parse_failure_{ts}.txt")
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(f"=== PARSE ERROR ===\n{e}\n\n=== RAW RESPONSE ===\n{response}")
            raise ValueError(f"JSON parse failed (raw saved to {debug_path}): {e}")


# ============================================================================
# MAIN — Process all sections of a protocol
# ============================================================================

def _build_hints_for_subsection(sub_content: str) -> dict:
    """Run Step 1 detectors on a subsection to get structured hints."""
    from our_method.step1_layered_parser import (
        _split_paragraphs, _detect_ascii_table, _detect_parameter_list,
        _detect_state_enumeration, _detect_field_format, _detect_timer_mentions,
    )

    paragraphs = _split_paragraphs(sub_content)
    structured_blocks = []
    timer_mentions = []

    for p in paragraphs:
        for detector, block_type in [
            (_detect_ascii_table, "table"),
            (_detect_parameter_list, "parameter_list"),
            (_detect_state_enumeration, "state_enumeration"),
            (_detect_field_format, "field_format"),
        ]:
            detected = detector(p)
            if detected:
                structured_blocks.append({
                    "block_type": block_type,
                    "paragraph_index": p["index"],
                    "char_offset": p["char_offset"],
                    "raw_text": p["text"][:500],
                    "parsed": detected,
                })

        timers = _detect_timer_mentions(p)
        if timers:
            timer_mentions.extend(timers)

    return {
        "structured_blocks": structured_blocks,
        "timer_mentions": timer_mentions,
    }


def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    from exp1_kg.config import PROTOCOLS, load_protocol_data
    from our_method.step1_layered_parser import _split_by_subsections

    proto = sys.argv[1] if len(sys.argv) > 1 else "POP3"
    dry_run = "--dry-run" in sys.argv

    print(f"{'='*70}")
    print(f"Step 2: Mini-Subgraph Extraction for {proto}")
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

    # Skip boilerplate sections
    _skip_tags = {
        "abstract", "table of contents", "toc", "references",
        "authors' addresses", "acknowledgements", "acknowledgments",
        "copyright", "disclaimer", "status of this memo",
        "index", "glossary", "appendices",
    }

    # Build extraction units: split sections into subsections, detect hints per subsection
    print(f"\nSplitting sections into subsections + detecting hints...")
    extraction_units = []

    for seg in segments:
        section_tag = seg.get("tag", "")
        tag_lower = section_tag.lower().strip()
        if any(skip in tag_lower for skip in _skip_tags):
            continue

        content = seg.get("content", "")

        # Split into subsections (Step 1's subsection splitter)
        subsections = _split_by_subsections(content)
        if len(subsections) < 2:
            # No subsections found — use the whole section, but skip if too large and no structure
            if len(content) > 20000:
                continue  # too large unstructured blob, skip
            hints = _build_hints_for_subsection(content)
            blocks = hints["structured_blocks"]
            has_content = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                            for b in blocks)
            if has_content or "state" in content.lower()[:2000]:
                extraction_units.append((section_tag, content, hints))
        else:
            for ss in subsections:
                sub_tag = f"{section_tag} > {ss['header']}"
                sub_content = ss["content"]
                # Skip very short or empty subsections
                if len(sub_content.strip()) < 100:
                    continue
                hints = _build_hints_for_subsection(sub_content)
                blocks = hints["structured_blocks"]
                has_hints = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                               for b in blocks)

                # Relevance filter: skip subsections unlikely to contain state machine info
                content_lower = sub_content[:3000].lower()
                _state_kw = {"state", "transition", "connect", "handshake", "close",
                            "listen", "syn", "fin", "ack", "timeout", "timer", "rst"}
                has_state_kw = any(kw in content_lower for kw in _state_kw)

                if has_hints or has_state_kw:
                    extraction_units.append((sub_tag, sub_content, hints))

    print(f"Extraction units: {len(extraction_units)} (from {len(segments)} sections)")

    if dry_run:
        print("\nDRY RUN — showing first 3 extraction units:")
        for i, (tag, content, hints) in enumerate(extraction_units[:3]):
            block_types = [b["block_type"] for b in hints["structured_blocks"]]
            print(f"  [{i+1}] {tag} | {len(content)} chars | hints: {block_types}")

    # Extract mini-subgraphs (cap at 20 most relevant units)
    MAX_UNITS = 15
    if len(extraction_units) > MAX_UNITS:
        # Prioritize units with structured hints, then by content length
        extraction_units.sort(key=lambda u: (
            any(b["block_type"] == "state_enumeration" for b in u[2]["structured_blocks"]),
            any(b["block_type"] == "parameter_list" for b in u[2]["structured_blocks"]),
            len(u[1]),
        ), reverse=True)
        extraction_units = extraction_units[:MAX_UNITS]
        print(f"Capped at {MAX_UNITS} most relevant units")

    # Set up output path early for incremental saving
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "exp1"
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"step2_subgraphs_{proto}.json")

    all_results = []
    for i, (tag, content, hints) in enumerate(extraction_units):
        print(f"\n  [{i+1}/{len(extraction_units)}] {tag} ({len(content)} chars)")
        sys.stdout.flush()

        result = extract_mini_subgraph(
            section_tag=tag,
            section_content=content,
            protocol=proto,
            rfc=rfc,
            step1_hints=hints,
            dry_run=dry_run,
        )

        if result["validation"]:
            print_validation_report(result["validation"], tag)
        if result["error"]:
            print(f"  ERROR: {result['error'][:200]}")
        sys.stdout.flush()

        all_results.append(result)

        # Incremental save — write after each unit so progress is never lost
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Print aggregate stats
    total_nodes = sum((r.get("validation") or {}).get("stats", {}).get("node_count", 0) for r in all_results)
    total_rels = sum((r.get("validation") or {}).get("stats", {}).get("relation_count", 0) for r in all_results)
    valid_count = sum(1 for r in all_results if (r.get("validation") or {}).get("valid", False))
    error_count = sum(1 for r in all_results if r.get("error"))

    print(f"\n{'='*70}")
    print(f"Aggregate: {total_nodes} nodes, {total_rels} relations across {len(all_results)} units")
    print(f"Valid: {valid_count}/{len(all_results)}  |  Errors: {error_count}")
    avg_nodes = total_nodes / max(1, len(all_results))
    avg_rels = total_rels / max(1, len(all_results))
    print(f"Average: {avg_nodes:.1f} nodes/unit, {avg_rels:.1f} relations/unit")


if __name__ == "__main__":
    main()
