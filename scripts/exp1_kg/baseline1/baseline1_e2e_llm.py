"""
Experiment 1 — Baseline 1: End-to-End LLM Generic Extraction (Section 4.2.1)

Feeds the FULL flattened RFC text to an LLM and asks it to directly output
a complete protocol state machine (states + transitions) as JSON.
Represents the "no knowledge engineering" lower bound.
"""

import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, RESULTS_DIR, PROTOCOLS,
    load_protocol_data, call_llm, OUTPUT_SCHEMA,
)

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


def build_full_rfc_prompt(segments: list) -> str:
    """Concatenate all RFC section contents into a single prompt."""
    full_text_parts = []
    for seg in segments:
        tag = seg.get("tag", "")
        content = seg.get("content", "")
        full_text_parts.append(f"=== {tag} ===\n{content}")

    full_text = "\n\n".join(full_text_parts)
    prompt = f"""Below is the complete text of an RFC protocol specification.

{full_text}

---

Based SOLELY on the RFC text above, extract the complete protocol state machine as JSON.
Output ONLY the JSON object, no explanation."""
    return prompt


def extract_json_from_response(response: str) -> dict:
    """Robust JSON extraction from LLM output (handles markdown fences)."""
    # Try to find JSON inside ```json ... ``` fences
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        json_str = m.group(1)
    else:
        # Try to find the first { ... } block
        m = re.search(r"\{.*\}", response, re.DOTALL)
        if m:
            json_str = m.group(0)
        else:
            json_str = response

    return json.loads(json_str)


def run_baseline1(protocol: str, data: dict) -> dict:
    """Run end-to-end LLM extraction for one protocol."""
    segments = data["segments"]

    prompt = build_full_rfc_prompt(segments)
    print(f"  [{protocol}] Prompt length: {len(prompt)} chars, {len(segments)} sections")

    try:
        response = call_llm(prompt, system_prompt=SYSTEM_PROMPT)
        extracted = extract_json_from_response(response)
        return extracted
    except Exception as e:
        print(f"  [{protocol}] ERROR: {e}")
        return {"states": [], "transitions": [], "error": str(e)}


def main():
    results = {}
    for proto in PROTOCOLS:
        print(f"\n{'='*50}")
        print(f"Processing {proto}...")
        try:
            data = load_protocol_data(proto)
        except FileNotFoundError as e:
            print(f"  Skipping {proto}: {e}")
            continue

        extracted = run_baseline1(proto, data)
        ground_truth = data["ground_truth"]

        results[proto] = {
            "extracted": extracted,
            "ground_truth": ground_truth,
        }

    # Save results
    out_path = os.path.join(RESULTS_DIR, "baseline1_e2e_llm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
