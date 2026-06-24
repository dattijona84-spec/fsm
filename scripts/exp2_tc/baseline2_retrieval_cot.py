"""
Experiment 2 — Baseline 2: Full-Text Retrieval + Chain-of-Thought (Section 4.3.1)

Bypasses KG construction entirely. Uses vector retrieval to match RFC text
fragments to test targets, then applies Chain-of-Thought prompting.
Represents the strongest "no-KG" baseline.
"""

import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from config import (
    DATA_DIR, RESULTS_DIR, PROTOCOLS,
    load_protocol_data, call_llm, TEST_INTENTS,
    load_kg_from_state_machine, derive_ground_truth_test_cases,
)

TOP_K = 8  # Retrieve more chunks for richer context

SYSTEM_PROMPT = """You are a network protocol test engineer. Given relevant RFC specification excerpts, generate precise conformance test cases using Chain-of-Thought reasoning.

For each test case, think step by step:
1. Which protocol state is being tested?
2. What is the triggering condition (event/timer/message)?
3. What is the expected behavior (action/transition)?
4. What are the preconditions and cleanup steps?

Then output a JSON array of test cases:
[
  {
    "test_id": "TC-<PROTOCOL>-<NNN>",
    "test_intent": "connectivity | boundary | timing",
    "preconditions": ["..."],
    "test_steps": [{"step": 1, "action": "...", "expected_reaction": "..."}],
    "expected_result": "...",
    "cleanup_steps": ["..."]
  }
]

Rigorously verify that each test case is directly supported by the provided RFC excerpts."""


def _get_embedding_fn():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except ImportError:
        raise ImportError("Install sentence-transformers: pip install sentence-transformers")


def build_index(segments: list):
    """Build vector index over RFC sections."""
    model = _get_embedding_fn()
    texts = [seg.get("content", "") for seg in segments]
    if not texts:
        return None, [], np.array([])
    embeddings = model.encode(texts, normalize_embeddings=True)
    return model, texts, embeddings


def retrieve_for_intent(model, texts, embeddings, intent: str, k: int = TOP_K):
    """Retrieve RFC sections relevant to a test intent."""
    intent_queries = {
        "connectivity": "establish connection handshake state transition path valid sequence",
        "boundary": "error handling invalid reset close RST abort exception boundary condition",
        "timing": "timeout timer retry keep-alive wait interval MSL retransmission",
    }
    query = intent_queries.get(intent, "protocol state transition")
    query_emb = model.encode([query], normalize_embeddings=True)
    sims = np.dot(embeddings, query_emb.T).flatten()
    top_indices = np.argsort(sims)[::-1][:k]
    return [(int(i), float(sims[i]), texts[i]) for i in top_indices]


def build_cot_prompt(retrieved_chunks: list, intent: str, protocol: str) -> str:
    """Build a Chain-of-Thought prompt with retrieved context."""
    intent_desc = TEST_INTENTS.get(intent, intent)

    chunks_text = "\n\n---\n\n".join(
        f"[Excerpt {i+1}, relevance={sim:.3f}]\n{txt[:3000]}"
        for i, (_, sim, txt) in enumerate(retrieved_chunks)
    )

    prompt = f"""You are testing the {protocol} protocol. Focus on **{intent_desc}** test scenarios.

Relevant RFC excerpts:
{chunks_text}

---

Using Chain-of-Thought reasoning, generate test cases for the **{intent}** category.

For each test case:
1. Identify the relevant protocol state from the excerpts
2. Identify the triggering event/condition
3. Determine the expected behavior
4. Specify preconditions and cleanup

Output ONLY a JSON array of test case objects."""
    return prompt


def extract_json_array(response: str):
    """Extract JSON array from LLM response."""
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        json_str = m.group(1)
    else:
        m = re.search(r"\[.*\]", response, re.DOTALL)
        json_str = m.group(0) if m else response
    return json.loads(json_str)


def run_baseline2(protocol: str, data: dict) -> list:
    """Generate test cases via retrieval + CoT for each test intent."""
    segments = data["segments"]
    print(f"  [{protocol}] Building index over {len(segments)} sections...")
    model, texts, embeddings = build_index(segments)

    if model is None:
        return []

    all_test_cases = []

    for intent in ["connectivity", "boundary", "timing"]:
        print(f"    Intent: {intent}")
        retrieved = retrieve_for_intent(model, texts, embeddings, intent, k=TOP_K)

        try:
            prompt = build_cot_prompt(retrieved, intent, protocol)
            response = call_llm(prompt, system_prompt=SYSTEM_PROMPT)
            cases = extract_json_array(response)
            if isinstance(cases, list):
                # Tag each case with the intent
                for tc in cases:
                    if "test_intent" not in tc:
                        tc["test_intent"] = intent
                all_test_cases.extend(cases)
                print(f"      Generated {len(cases)} test cases")
        except Exception as e:
            print(f"      ERROR: {e}")

    print(f"  [{protocol}] Total: {len(all_test_cases)} test cases")
    return all_test_cases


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

        generated = run_baseline2(proto, data)
        ground_truth = derive_ground_truth_test_cases(proto)

        all_results[proto] = {
            "generated_test_cases": generated,
            "ground_truth_test_cases": ground_truth,
        }

    out_path = os.path.join(RESULTS_DIR, "exp2_baseline2_retrieval_cot.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
