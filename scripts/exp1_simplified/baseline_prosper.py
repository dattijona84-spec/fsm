"""
PROSPER Reproduction (HotNets 2023).
P. Sharma & V. Yegneswaran, "PROSPER: Extracting Protocol Specifications Using LLMs."

Core logic:
  1. Chunk RFC text by subsections
  2. Per-subsection: LLM extracts states + transitions (no ontology, no hints)
  3. Merge all partial extractions — deduplicate by name
  4. Evaluate via SBERT (same as our main experiments)
"""
import json, os, sys, re, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)

# Load API key before importing config (which caches empty key if .env not found)
_ENV_PATH = os.path.join(HERE, "..", "..", "..", ".env")
if os.path.exists(_ENV_PATH):
    with open(_ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("API_KEY", ""))

from exp1_kg.config import RESULTS_DIR, load_protocol_data, PROTOCOLS, FAST_MODEL, LLM_TEMPERATURE
from our_method.step1_layered_parser import _split_by_subsections

OUT_DIR = os.path.join(RESULTS_DIR, "prosper_repro")
os.makedirs(OUT_DIR, exist_ok=True)

# PROSPER greedy prompt — no ontology, simple instruction, JSON output
PROSPER_SYSTEM = """You are a network protocol analyst. Extract the protocol state machine from RFC text."""

PROSPER_USER_TEMPLATE = """Extract the complete state machine from the following RFC section.

=== {section_tag} ===
{section_content}

Return ONLY a JSON object:
{{
  "states": ["state1", "state2", ...],
  "initial_state": "state_name",
  "final_states": ["state1", ...],
  "transitions": [
    {{"from": "state1", "event": "trigger", "action": "response", "to": "state2"}},
    ...
  ]
}}

Rules:
- Use exact state names from the text
- A transition MUST have from, event, action, and to fields
- If no initial/final states are clear, set to null / []
"""


def chunk_sections(segments):
    """Chunk RFC into subsections (same splitter, no keyword filtering)."""
    units = []
    for seg in segments:
        tag = seg.get("tag", "")
        content = seg.get("content", "")
        if len(content) > 30000:
            subs = _split_by_subsections(content)
            if len(subs) > 1:
                for ss in subs:
                    if len(ss["content"].strip()) > 100:
                        units.append((f"{tag} > {ss['header']}", ss["content"]))
                continue
        if len(content.strip()) > 100:
            units.append((tag, content))
    return units


def extract_one(tag, content, model_name: str):
    """Extract FSM from one section using PROSPER-style prompt."""
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", os.environ.get("API_KEY", "")),
        base_url=os.environ.get("OPENAI_BASE_URL", os.environ.get("BASE_URL", "")))

    prompt = PROSPER_USER_TEMPLATE.format(
        section_tag=tag, section_content=content[:15000])

    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": PROSPER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=4096,
            timeout=120,
        )
        output = resp.choices[0].message.content
    except Exception as e:
        return {"section": tag, "extracted": None, "error": str(e), "model": model_name}

    # Parse JSON (PROSPER uses JSON output)
    try:
        m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', output, re.DOTALL)
        json_str = m.group(1) if m else output
        m2 = re.search(r'\{.*\}', json_str, re.DOTALL)
        if m2: json_str = m2.group(0)
        parsed = json.loads(json_str)
        return {"section": tag, "extracted": parsed, "error": None, "model": model_name}
    except Exception as e:
        return {"section": tag, "extracted": None, "error": f"Parse: {str(e)[:80]}", "model": model_name}


def merge_partials(partials):
    """Merge partial FSMs: union of states, union of transitions, dedup by key."""
    all_states = []
    seen_states = set()
    all_trans = []
    seen_trans = set()
    initial = None
    finals = set()

    for p in partials:
        if not p: continue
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
        if not initial and p.get("initial_state"):
            initial = p["initial_state"].strip()
        for f in p.get("final_states", []):
            finals.add(f.strip())

    return {
        "states": all_states,
        "initial_state": initial or (all_states[0] if all_states else ""),
        "final_states": list(finals),
        "transitions": all_trans,
    }


def run_prosper(proto: str, model_name: str | None = None, out_dir: str | None = None):
    """Run PROSPER reproduction for one protocol."""
    model_name = model_name or FAST_MODEL
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  PROSPER Reproduction: {proto}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")

    data = load_protocol_data(proto)
    segments = data["segments"]

    units = chunk_sections(segments)
    print(f"  {len(units)} chunks")

    results = []
    partials = []
    for i, (tag, content) in enumerate(units):
        print(f"  [{i+1}/{len(units)}] {tag[:70]} ({len(content)}c)")
        r = extract_one(tag, content, model_name=model_name)
        if r.get("error"):
            print(f"    ERROR: {r['error'][:100]}")
        elif r.get("extracted"):
            s_count = len(r["extracted"].get("states", []))
            t_count = len(r["extracted"].get("transitions", []))
            print(f"    {s_count} states, {t_count} transitions")
            partials.append(r["extracted"])
        else:
            print(f"    No FSM content")
        results.append(r)

        # Save incrementally
        step1_path = os.path.join(out_dir, f"prosper_{proto}.json")
        with open(step1_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Merge
    merged = merge_partials(partials)
    print(f"\n  Merged: {len(merged['states'])} states, {len(merged['transitions'])} transitions")

    merged_path = os.path.join(out_dir, f"prosper_{proto}_merged.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {merged_path}")

    bundle = {
        "protocol": proto,
        "model": model_name,
        "chunks": results,
        "final_fsm": merged,
    }
    bundle_path = os.path.join(out_dir, f"prosper_{proto}_bundle.json")
    with open(bundle_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
    print(f"  Saved bundle: {bundle_path}")

    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("protocols", nargs="*", default=["TCP"], help="Protocol names")
    parser.add_argument("--all", action="store_true", help="Run all protocols")
    parser.add_argument("--model", default=FAST_MODEL, help="Model name")
    parser.add_argument("--out-dir", default=OUT_DIR, help="Output directory")
    args = parser.parse_args()

    targets = PROTOCOLS if args.all else [p.upper() for p in args.protocols]
    for proto in targets:
        run_prosper(proto, model_name=args.model, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
