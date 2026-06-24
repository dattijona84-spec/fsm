"""
Experiment 1 — Baseline 1 variant: E2E LLM WITHOUT table content.

Simulates feeding a raw PDF to the LLM without document structure parsing:
ASCII tables (which contain critical state machine data) are stripped from
the input. Comparing this against the original B1 (with tables) quantifies
the value of Step 1's table-preserving document cleaning.

Usage:
    python baseline1_no_tables.py              # all 14 protocols
    python baseline1_no_tables.py TCP SIP      # specific protocols
"""

import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, RESULTS_DIR, PROTOCOLS, load_protocol_data, call_llm

SYSTEM_PROMPT = """You are a network protocol analyst. Given the full text of an RFC specification, extract the complete protocol state machine.

Output ONLY valid JSON in the following schema:
{
  "states": ["list of all protocol states"],
  "initial_state": "the initial state name",
  "final_states": ["list of terminal/final states"],
  "transitions": [
    {
      "from": "source state",
      "event": "triggering event (receive X, send Y, timeout, user command)",
      "action": "resulting action",
      "to": "target state"
    }
  ]
}

Rules:
- Include EVERY state mentioned in the specification.
- Include EVERY state transition described.
- Use exact state names from the RFC.
- Describe events and actions concisely in English.
- If the RFC describes multiple state machines, merge them into one coherent machine.
- Do NOT invent states or transitions not present in the text."""


def is_table_block(text):
    """Detect if a text block is an ASCII table (bordered or pipe-separated)."""
    lines = text.strip().split("\n")
    if len(lines) < 3:
        return False

    border_lines = sum(1 for L in lines if re.match(r"^[\s]*\+[\-]+\+", L))
    pipe_lines = sum(1 for L in lines if re.match(r"^[\s]*\|.+\|", L))

    if border_lines >= 2 and pipe_lines >= 1:
        # Distinguish table from ASCII state diagram
        between = "\n".join(lines[border_lines[0]:border_lines[1]])
        diagram_chars = sum(1 for c in between if c in "<>\\/>")
        if diagram_chars > 5:
            return False
        return True

    # Multi-column fixed-width table (3+ columns, short cells)
    if len(lines) >= 3:
        short_col_lines = 0
        all_parts = []
        for L in lines:
            parts = [p.strip() for p in re.split(r"\s{3,}", L) if p.strip()]
            if len(parts) >= 3 and all(len(p) < 80 for p in parts):
                short_col_lines += 1
            all_parts.extend(parts)
        if short_col_lines >= len(lines) * 0.5 and all_parts:
            avg_len = sum(len(p) for p in all_parts) / len(all_parts)
            if avg_len < 60:
                return True

    return False


def strip_tables_from_segments(segments):
    """Remove table paragraphs from all segments. Returns {stripped_count, text}."""
    stripped_count = 0
    cleaned_text_parts = []

    for seg in segments:
        tag = seg.get("tag", "")
        content = seg.get("content", "")

        blocks = content.split("\n\n")
        kept_blocks = []
        for block in blocks:
            if is_table_block(block):
                stripped_count += 1
            else:
                kept_blocks.append(block)

        if kept_blocks:
            cleaned_text_parts.append(f"=== {tag} ===\n" + "\n\n".join(kept_blocks))

    return {
        "stripped_tables": stripped_count,
        "full_text": "\n\n".join(cleaned_text_parts),
    }


def build_prompt(segments):
    """Build prompt with table content removed."""
    result = strip_tables_from_segments(segments)
    print(f"    Stripped {result['stripped_tables']} tables from {len(segments)} sections")

    return f"""Below is the complete text of an RFC protocol specification.
NOTE: ASCII tables have been removed from the text (simulating raw PDF input).

{result['full_text']}

---

Based SOLELY on the RFC text above, extract the complete protocol state machine as JSON.
Output ONLY the JSON object, no explanation."""


def extract_json_from_response(response):
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        json_str = m.group(1)
    else:
        m = re.search(r"\{.*\}", response, re.DOTALL)
        if m:
            json_str = m.group(0)
        else:
            json_str = response
    return json.loads(json_str)


def run(protocols):
    results = {}
    for proto in protocols:
        print(f"\n{'='*50}")
        print(f"Processing {proto} (NO TABLES)...")
        try:
            data = load_protocol_data(proto)
        except FileNotFoundError as e:
            print(f"  Skipping {proto}: {e}")
            continue

        prompt = build_prompt(data["segments"])
        print(f"  [{proto}] Prompt length: {len(prompt)} chars")

        try:
            response = call_llm(prompt, system_prompt=SYSTEM_PROMPT)
            extracted = extract_json_from_response(response)
        except Exception as e:
            print(f"  [{proto}] ERROR: {e}")
            extracted = {"states": [], "transitions": [], "error": str(e)}

        results[proto] = {
            "extracted": extracted,
            "ground_truth": data["ground_truth"],
        }

    out_path = os.path.join(RESULTS_DIR, "baseline1_no_tables.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else PROTOCOLS
    targets = [p.upper() for p in targets]
    run(targets)
