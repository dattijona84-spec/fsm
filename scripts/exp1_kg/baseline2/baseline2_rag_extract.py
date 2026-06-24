"""
Experiment 1 — Baseline 2: RAG Direct Extraction (Section 4.2.1)

Chunks RFC by section, builds a vector index, and for each target section
retrieves Top-K similar chunks. The LLM extracts triples from the retrieved
local context only — no global KG is constructed.
"""

import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import (
    DATA_DIR, RESULTS_DIR, PROTOCOLS,
    load_protocol_data, call_llm,
)

# RAG parameters
TOP_K = 5
CHUNK_OVERLAP = 0  # sections are natural boundaries

SYSTEM_PROMPT = """You are a network protocol analyst. Given RFC specification text excerpts, extract protocol states and transitions.

Output ONLY valid JSON:
{
  "states": ["list of protocol states mentioned in the excerpts"],
  "transitions": [
    {
      "from": "source state",
      "event": "triggering event",
      "action": "resulting action",
      "to": "target state"
    }
  ]
}

Rules:
- Extract ONLY states and transitions explicitly mentioned in the provided excerpts.
- Use exact state names from the text.
- Do NOT invent states or transitions."""


def _get_vectorizer():
    """Lazy-load TF-IDF vectorizer (no torch/Sentence-BERT dependency)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(max_features=5000, stop_words="english")


def build_index(segments: list):
    """Build a TF-IDF vector index over RFC sections."""
    vectorizer = _get_vectorizer()
    texts = [seg.get("content", "") for seg in segments]
    if not texts or all(not t.strip() for t in texts):
        return None, [], np.array([])

    embeddings = vectorizer.fit_transform(texts).toarray()
    # L2-normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    return vectorizer, texts, embeddings


def retrieve_top_k(vectorizer, query: str, texts: list, embeddings: np.ndarray, k: int = TOP_K):
    """Retrieve Top-K most similar sections for a query using TF-IDF cosine similarity."""
    query_vec = vectorizer.transform([query]).toarray()
    query_norm = np.linalg.norm(query_vec)
    if query_norm > 0:
        query_vec = query_vec / query_norm
    sims = np.dot(embeddings, query_vec.T).flatten()
    top_indices = np.argsort(sims)[::-1][:k]
    return [(int(i), float(sims[i]), texts[i]) for i in top_indices if sims[i] > 0]


def build_extraction_prompt(retrieved_chunks: list, section_tag: str) -> str:
    """Build a prompt from retrieved chunks for extracting a specific section's triples."""
    chunks_text = "\n\n---\n\n".join(
        f"[Chunk {i+1}, similarity={sim:.3f}]\n{txt[:2000]}"
        for i, (_, sim, txt) in enumerate(retrieved_chunks)
    )

    prompt = f"""The following RFC text excerpts are relevant to section "{section_tag}".

{chunks_text}

---

Extract the protocol states and transitions described in these excerpts.
Output ONLY the JSON object."""
    return prompt


def merge_partial_results(partial_results: list) -> dict:
    """Merge partial state machine extractions from multiple sections.

    Simple strategy: union all states, deduplicate by normalized name,
    union all transitions, deduplicate by (from, event, action, to) tuple.
    """
    all_states = set()
    all_transitions = []
    seen_trans = set()

    for result in partial_results:
        if "states" in result:
            for s in result["states"]:
                all_states.add(s.strip())

        if "transitions" in result:
            for t in result["transitions"]:
                key = (
                    t.get("from", "").strip(),
                    t.get("event", "").strip(),
                    t.get("action", "").strip(),
                    t.get("to", "").strip(),
                )
                if key not in seen_trans:
                    seen_trans.add(key)
                    all_transitions.append(t)

    # Try to identify initial/final states heuristically
    states_list = sorted(all_states)
    from_states = {t.get("from", "").strip() for t in all_transitions}
    to_states = {t.get("to", "").strip() for t in all_transitions}

    # States with no incoming transitions = candidate initial states
    initial_candidates = from_states - to_states
    initial_state = list(initial_candidates)[0] if initial_candidates else (states_list[0] if states_list else "")

    # States with no outgoing transitions = candidate final states
    final_candidates = to_states - from_states

    return {
        "states": states_list,
        "initial_state": initial_state,
        "final_states": sorted(final_candidates),
        "transitions": all_transitions,
    }


def extract_json_from_response(response: str) -> dict:
    """Robust JSON extraction."""
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        json_str = m.group(1)
    else:
        m = re.search(r"\{.*\}", response, re.DOTALL)
        json_str = m.group(0) if m else response

    return json.loads(json_str)


def run_baseline2(protocol: str, data: dict) -> dict:
    """Run RAG-based extraction for one protocol."""
    segments = data["segments"]
    print(f"  [{protocol}] Building index over {len(segments)} sections...")

    model, texts, embeddings = build_index(segments)
    if model is None:
        return {"states": [], "transitions": [], "error": "Empty segments"}

    partial_results = []

    # For each section that likely contains state machine info, retrieve & extract
    state_keywords = ["state", "transition", "machine", "diagram", "connect", "handshake"]
    for i, seg in enumerate(segments):
        content = seg.get("content", "")
        # Only query sections that might contain state machine info
        content_lower = content[:500].lower() + seg.get("section_name", "").lower()
        if not any(kw in content_lower for kw in state_keywords):
            continue

        tag = seg.get("tag", f"Section {i}")
        query = f"protocol states transitions {seg.get('section_name', '')}"

        retrieved = retrieve_top_k(model, query, texts, embeddings, k=TOP_K)

        try:
            prompt = build_extraction_prompt(retrieved, tag)
            response = call_llm(prompt, system_prompt=SYSTEM_PROMPT)
            extracted = extract_json_from_response(response)
            partial_results.append(extracted)
            print(f"    Section '{tag}': {len(extracted.get('states',[]))} states, {len(extracted.get('transitions',[]))} transitions")
        except Exception as e:
            print(f"    Section '{tag}': ERROR {e}")

    merged = merge_partial_results(partial_results)
    print(f"  [{protocol}] Merged: {len(merged['states'])} states, {len(merged['transitions'])} transitions")
    return merged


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

        extracted = run_baseline2(proto, data)
        results[proto] = {
            "extracted": extracted,
            "ground_truth": data["ground_truth"],
        }

    out_path = os.path.join(RESULTS_DIR, "baseline2_rag_extract.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
