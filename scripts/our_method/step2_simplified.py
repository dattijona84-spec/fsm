"""
Step 2 — Simplified Extraction (PSMBench-aligned flat format).

Uses flat state machine format directly aligned with PSMBench ground truth:
    {"states": [...], "initial_state": "...", "final_states": [...],
     "transitions": [{"from":..., "event":..., "action":..., "to":...}]}

This avoids the OUTGOING/TO_STATE omission problem — from/to are embedded
in each transition, not stored as separate relations.

Usage:
    python step2_simplified.py SIP          # single protocol
    python step2_simplified.py SIP --chat   # use deepseek-chat (free)
    python step2_simplified.py SIP --dry-run  # show what would run
"""

import json, os, sys, re, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)

_ENV_PATH = os.path.join(HERE, "..", "..", "..", ".env")
if os.path.exists(_ENV_PATH):
    with open(_ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("API_KEY", ""))

from exp1_kg.config import PROTOCOLS, RESULTS_DIR, load_protocol_data, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE

STEP1_SIMPLE_DIR = os.path.join(HERE, "..", "..", "results", "exp1", "step1")


# ============================================================================
# Prompt — Flat PSMBench format (from/to embedded in each transition)
# ============================================================================

SIMPLIFIED_SYSTEM_PROMPT = """You extract protocol state machines from RFC text. Output ONLY a JSON object with this exact structure:

{
  "states": ["state1", "state2", ...],
  "initial_state": "state_name_or_null",
  "final_states": ["state1", ...],
  "transitions": [
    {"from": "state1", "event": "trigger description", "action": "response description", "to": "state2"},
    ...
  ]
}

Rules:
1. Use EXACT state names from the RFC text.
2. Every transition MUST have all 4 fields: from, event, action, to.
3. from and to must reference states that exist in the "states" list.
4. If no initial/final states are clear, use null / [].
5. Do NOT invent states or transitions not described in the text.
6. Extract at most 30 states and 50 transitions per section."""


def build_user_prompt(tag, content, elements=None):
    """Build prompt with hints from step1_simple elements."""
    hint_text = ""
    if elements:
        hint_parts = []
        for e in elements:
            t = e["type"]
            c = e["content"]
            if t == "state_list" and c:
                hint_parts.append(f"  - States: {', '.join(c)}")
            elif t == "param_list" and c:
                names = [p.get("name", "?") for p in c]
                hint_parts.append(f"  - Parameters: {', '.join(names)}")
            elif t == "table" and isinstance(c, dict):
                hint_parts.append(
                    f"  - Table: {c.get('row_count','?')} rows, "
                    f"headers={c.get('headers',[])}")
            elif t == "field_format":
                hint_parts.append("  - Packet header format diagram detected")
        if hint_parts:
            hint_text = "[STRUCTURED HINTS — verify against text below]\n" + \
                        "\n".join(hint_parts) + "\n\n"

    return f"""Section: {tag}

{hint_text}=== RFC TEXT ===
{content}

Extract the protocol state machine from this section. Output ONLY a JSON object with states, initial_state, final_states, and transitions (each with from/event/action/to)."""


def call_llm(client, tag, content, elements=None, model="deepseek-chat"):
    """Call LLM with shared client, return parsed + validated flat state machine."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SIMPLIFIED_SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(tag, content, elements)},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=4096,
            timeout=120,
        )
        output = resp.choices[0].message.content
    except Exception as e:
        return {"error": str(e), "section_tag": tag}

    # Parse JSON
    try:
        m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', output, re.DOTALL)
        json_str = m.group(1) if m else output
        m2 = re.search(r'\{.*\}', json_str, re.DOTALL)
        if m2:
            json_str = m2.group(0)
        parsed = json.loads(json_str)
    except Exception as e:
        return {"error": f"JSON parse: {e}", "raw": output[:300] if output else "EMPTY", "section_tag": tag}

    # Validate flat format
    states = parsed.get("states", [])
    transitions = parsed.get("transitions", [])
    initial = parsed.get("initial_state")
    finals = parsed.get("final_states", [])

    errors = []
    state_set = set(states)

    for i, t in enumerate(transitions):
        for field in ["from", "event", "action", "to"]:
            if not t.get(field):
                errors.append(f"T{i}: missing '{field}'")
        if t.get("from") and t["from"] not in state_set:
            errors.append(f"T{i}: from='{t['from']}' not in states")
        if t.get("to") and t["to"] not in state_set:
            errors.append(f"T{i}: to='{t['to']}' not in states")

    if initial and initial not in state_set:
        errors.append(f"initial_state='{initial}' not in states")
    for f in finals:
        if f not in state_set:
            errors.append(f"final_state='{f}' not in states")

    return {
        "extracted": {
            "states": states,
            "initial_state": initial,
            "final_states": finals,
            "transitions": transitions,
        },
        "validation": {
            "stats": {
                "state_count": len(states),
                "transition_count": len(transitions),
            },
            "errors": errors,
            "valid": len(errors) == 0 and len(states) > 0,
        },
        "error": None,
        "section_tag": tag,
    }


# ============================================================================
# Section selection (same improved logic as updated batch_run.py)
# ============================================================================

def load_step1_simple(protocol):
    """Load pre-computed step1_simple output. Returns list of sections."""
    path = os.path.join(STEP1_SIMPLE_DIR, f"step1_simple_{protocol}.json")
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found. Run step1_simple.py {protocol} first.")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_extraction_units_from_simple(step1_sections):
    """Build extraction units from step1_simple output.

    Groups elements by their per-element section_tag (which includes subsection
    headers like "Section 17 > 17.1.1.1"), giving fine-grained extraction units.

    Returns list of (tag, text_content, structured_elements).
    """

    _skip_patterns = [
        r"\babstract\b", r"table\s+of\s+contents", r"\btoc\b",
        r"\breferences\b", r"authors?['']?\s*address",
        r"acknowledg?ements", r"copyright", r"disclaimer",
        r"status\s+of\s+this\s+memo", r"\bindex\b(?!\s+of\b)", r"\bglossary\b",
    ]
    _skip_re = re.compile("|".join(_skip_patterns), re.IGNORECASE)

    _state_kw = {"state", "transition", "handshake", "close",
                "listen", "syn", "fin", "ack", "timeout", "timer", "rst",
                "reply", "authenticate", "transfer", "lease", "renew",
                "register", "invite", "establish", "terminate", "initiate",
                "discover", "offer", "accept", "reject", "configure",
                "acknowledge", "sequence", "diagram", "overview",
                "finite state", "state machine", "fsm", "automaton", "state diagram"}

    # Group elements by their individual section_tag (preserves subsection granularity)
    groups = {}  # tag → {"text": [...], "structured": [...]}
    for sec in step1_sections:
        for e in sec.get("elements", []):
            tag = e.get("section_tag", sec["section_tag"])
            if tag not in groups:
                groups[tag] = {"text": [], "structured": []}
            if e["type"] == "text":
                groups[tag]["text"].append(e["content"])
            else:
                groups[tag]["structured"].append(e)

    extraction_units = []

    for tag, group in groups.items():
        if _skip_re.search(tag):
            continue

        full_text = "\n\n".join(group["text"])
        if len(full_text.strip()) < 100:
            continue

        has_hints = any(e["type"] in ("state_list", "param_list", "table")
                       for e in group["structured"])
        text_lower = full_text[:5000].lower()
        has_state_kw = any(kw in text_lower for kw in _state_kw)

        if has_hints or has_state_kw:
            extraction_units.append((tag, full_text, group["structured"]))

    print(f"  Extraction units: {len(extraction_units)} (from {len(groups)} sub-sections)")

    # Fallback: too few → add all hint-bearing units
    MIN_UNITS = 5
    if len(extraction_units) < MIN_UNITS:
        print(f"  Only {len(extraction_units)} units, adding hint-only units...")
        existing_tags = set(u[0] for u in extraction_units)
        for tag, group in groups.items():
            if tag in existing_tags or _skip_re.search(tag):
                continue
            if group["structured"]:
                full_text = "\n\n".join(group["text"])
                if len(full_text.strip()) >= 100:
                    extraction_units.append((tag, full_text, group["structured"]))
                    existing_tags.add(tag)
        print(f"  After fallback: {len(extraction_units)} units")

    # Sort and cap
    MAX_UNITS = 25
    if len(extraction_units) > MAX_UNITS:
        _SM_TITLE_KW = {"state machine", "state diagram", "automaton", "transaction",
                        "fsm", "finite state", "states and transitions"}
        extraction_units.sort(key=lambda u: (
            any(kw in u[0].lower() for kw in _SM_TITLE_KW),
            any(e["type"] == "state_list" for e in u[2]),
            any(e["type"] == "table" for e in u[2]),
            len(u[1]),
        ), reverse=True)
        extraction_units = extraction_units[:MAX_UNITS]
        print(f"  Capped at {MAX_UNITS} units")

    return extraction_units


# ============================================================================
# Merge partials → single state machine
# ============================================================================

def merge_partials(partials):
    """Merge per-section partial state machines into one.
    Union of states, union of transitions with dedup by (from, event, to) key.
    """
    all_states = []
    seen_states = set()
    all_trans = []
    seen_trans = set()
    initial_candidates = []  # (initial_state, section_tag)
    finals = set()

    for p in partials:
        if not p:
            continue
        tag = p.get("_section_tag", "?")
        for s in p.get("states", []):
            key = s.strip().lower().replace("-", "_").replace(" ", "_")
            if key not in seen_states:
                seen_states.add(key)
                all_states.append(s.strip())
        for t in p.get("transitions", []):
            key = (t.get("from", "").strip().lower(),
                   t.get("to", "").strip().lower(),
                   t.get("event", "").strip().lower())
            if key not in seen_trans:
                seen_trans.add(key)
                all_trans.append(t)
        if p.get("initial_state"):
            initial_candidates.append((p["initial_state"].strip(), tag))
        for f in p.get("final_states", []):
            finals.add(f.strip())

    # Resolve initial state: pick most common, warn on conflicts
    initial = None
    if initial_candidates:
        from collections import Counter
        init_counts = Counter(s for s, _ in initial_candidates)
        ((most_common, count),) = init_counts.most_common(1) or [((None, 0),)]
        initial = most_common
        # Detect conflicts
        unique_inits = set(s for s, _ in initial_candidates)
        if len(unique_inits) > 1:
            for init_name, tag in initial_candidates:
                if init_name != initial:
                    print(f"    [WARN] initial_state conflict: '{init_name}' from '{tag}' "
                          f"ignored (using '{initial}')")

    return {
        "states": all_states,
        "initial_state": initial or (all_states[0] if all_states else ""),
        "final_states": list(finals),
        "transitions": all_trans,
    }


def run(protocol, model="deepseek-chat", dry_run=False):
    print(f"\n{'='*70}")
    print(f"Step 2 Simplified: {protocol}  (model={model})")
    print(f"{'='*70}")

    # Load step1_simple
    print(f"\n  Loading step1_simple output...")
    step1_sections = load_step1_simple(protocol)
    if step1_sections is None:
        print("  ERROR: Run step1_simple.py first.")
        return

    # Show hint summary
    state_hints = []
    for sec in step1_sections:
        for e in sec.get("elements", []):
            if e["type"] == "state_list":
                state_hints.append((sec["section_tag"], e["content"]))
    if state_hints:
        print(f"  State list hints found in {len(state_hints)} sections:")
        for tag, states in state_hints:
            print(f"    [{tag[:70]}]: {', '.join(states[:10])}")

    print(f"\n  Building extraction units...")
    extraction_units = build_extraction_units_from_simple(step1_sections)

    print(f"\n  Selected units:")
    for i, (tag, content, struct) in enumerate(extraction_units):
        elem_types = [e["type"] for e in struct]
        print(f"  [{i+1:2d}] {tag[:75]} ({len(content)}c) {elem_types if elem_types else ''}")

    if dry_run:
        print(f"\n  DRY RUN — no API calls made.")
        return

    # Run extraction — single client for all units
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", os.environ.get("API_KEY", "")),
        base_url=os.environ.get("OPENAI_BASE_URL", os.environ.get("BASE_URL", "")))

    out_path = os.path.join(RESULTS_DIR, f"step2_subgraphs_{protocol}_simplified.json")
    all_results = []
    partials = []

    for i, (tag, content, struct_elems) in enumerate(extraction_units):
        print(f"\n  [{i+1}/{len(extraction_units)}] {tag[:70]} ({len(content)}c)")
        sys.stdout.flush()

        result = call_llm(client, tag, content, struct_elems, model=model)

        if result.get("error"):
            print(f"    ERROR: {result['error'][:120]}")
        else:
            v = result["validation"]
            s = v["stats"]
            print(f"    {s['state_count']} states, {s['transition_count']} transitions")
            if v.get("errors"):
                print(f"    WARNINGS: {v['errors'][:3]}")
            result["extracted"]["_section_tag"] = tag
            partials.append(result["extracted"])

        all_results.append(result)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        sys.stdout.flush()

    total_states = sum(
        (r.get("validation") or {}).get("stats", {}).get("state_count", 0)
        for r in all_results if not r.get("error"))
    total_trans = sum(
        (r.get("validation") or {}).get("stats", {}).get("transition_count", 0)
        for r in all_results if not r.get("error"))
    valid_count = sum(1 for r in all_results
                      if (r.get("validation") or {}).get("valid") and not r.get("error"))
    error_count = sum(1 for r in all_results if r.get("error"))

    print(f"\n  Raw: {total_states} state mentions, {total_trans} transition mentions "
          f"across {valid_count}/{len(all_results)} valid units ({error_count} errors)")

    # Merge
    merged = merge_partials(partials)
    print(f"  Merged: {len(merged['states'])} unique states, {len(merged['transitions'])} unique transitions")

    merged_path = out_path.replace(".json", "_merged.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {out_path}")
    print(f"  Saved: {merged_path}")
    print(f"\n  Next: python our_method/fuse_and_eval.py {protocol}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", nargs="?", default="SIP")
    parser.add_argument("--chat", action="store_true",
                        help="Use deepseek-chat (free, default: pro)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show extraction plan without API calls")
    args = parser.parse_args()

    model = "deepseek-chat" if args.chat else "deepseek-v4-pro"
    run(args.protocol.upper(), model=model, dry_run=args.dry_run)
