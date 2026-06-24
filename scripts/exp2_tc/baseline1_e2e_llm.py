"""
Experiment 2 — Baseline 1: End-to-End LLM Direct Generation (Section 4.3.1)

No KG construction, no retrieval, no CoT. Feeds the raw RFC text directly
to the LLM and asks it to generate test cases. Represents the absolute
lower bound of "no structured knowledge support."
"""

import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_DIR, RESULTS_DIR, PROTOCOLS,
    load_protocol_data, call_llm, TEST_INTENTS, TEST_CASE_SCHEMA,
    load_kg_from_state_machine, derive_ground_truth_test_cases,
)

SYSTEM_PROMPT = """You are a network protocol test engineer. Given an RFC protocol specification, generate comprehensive conformance test cases.

Output a JSON array of test case objects:
[
  {
    "test_id": "TC-<PROTOCOL>-<NNN>",
    "test_intent": "connectivity | boundary | timing",
    "preconditions": ["prerequisite conditions"],
    "test_steps": [
      {
        "step": 1,
        "action": "what the tester does",
        "expected_reaction": "what the DUT should do"
      }
    ],
    "expected_result": "final expected state",
    "cleanup_steps": ["steps to restore state"]
  }
]

Generate test cases covering:
1. Connectivity: every valid state transition path
2. Boundary: error handling, invalid inputs, reset conditions
3. Timing: timeouts, keep-alive, retry mechanisms

Base test cases STRICTLY on the RFC text provided. Do NOT invent protocol behaviors."""


def build_direct_prompt(data: dict) -> str:
    """Build prompt with full RFC text directly."""
    segments = data["segments"]
    full_text_parts = []
    for seg in segments:
        tag = seg.get("tag", "")
        content = seg.get("content", "")
        full_text_parts.append(f"=== {tag} ===\n{content}")

    full_text = "\n\n".join(full_text_parts)

    prompt = f"""Below is the complete text of an RFC protocol specification.

{full_text}

---

Based on the RFC above, generate a comprehensive set of conformance test cases
covering connectivity, boundary, and timing scenarios.

Output ONLY a JSON array of test case objects, no explanation."""
    return prompt


def extract_json_array(response: str):
    """Extract JSON array from LLM response."""
    import re
    # Try ```json ... ``` fence
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        json_str = m.group(1)
    else:
        # Try to find the first [ ... ] block
        m = re.search(r"\[.*\]", response, re.DOTALL)
        json_str = m.group(0) if m else response

    return json.loads(json_str)


def run_baseline1(protocol: str, data: dict) -> list:
    """Generate test cases directly from raw RFC text."""
    prompt = build_direct_prompt(data)
    print(f"  [{protocol}] Prompt length: {len(prompt)} chars")

    try:
        response = call_llm(prompt, system_prompt=SYSTEM_PROMPT)
        test_cases = extract_json_array(response)
        if not isinstance(test_cases, list):
            test_cases = [test_cases]
        print(f"  [{protocol}] Generated {len(test_cases)} test cases")
        return test_cases
    except Exception as e:
        print(f"  [{protocol}] ERROR: {e}")
        return []


def main():
    all_results = {}

    for proto in PROTOCOLS:
        print(f"\n{'='*50}")
        print(f"Processing {proto}...")
        try:
            data = load_protocol_data(proto)
        except FileNotFoundError as e:
            print(f"  Skipping {proto}: {e}")
            continue

        generated = run_baseline1(proto, data)
        ground_truth = derive_ground_truth_test_cases(proto)

        all_results[proto] = {
            "generated_test_cases": generated,
            "ground_truth_test_cases": ground_truth,
        }

    out_path = os.path.join(RESULTS_DIR, "exp2_baseline1_e2e_llm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
