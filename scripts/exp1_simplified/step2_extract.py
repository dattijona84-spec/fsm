"""
Step 2 Extract: Call LLM (deepseek-chat, free) with simplified ontology.
Only State + Transition. ALL subsections (no keyword filter).
Input:  outputs/step1_sections_{protocol}.json
Output: outputs/step2_extracted_{protocol}.json
"""
import json, os, sys, re, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)

# Load API key
_ENV_PATH = os.path.join(HERE, "..", "..", "..", ".env")
if os.path.exists(_ENV_PATH):
    with open(_ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("API_KEY", ""))

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "exp1", "simplified")

SYSTEM_PROMPT = """You extract protocol state machines from RFC text.

ONLY use these types:
- State: name (exact RFC name), description, is_initial (true/false), is_final (true/false)
- Transition: name (short event name), description (trigger + action)

ONLY use these relations:
- OUTGOING: State -> Transition
- TO_STATE: Transition -> State

Rules:
1. ONLY State and Transition. No other node types.
2. Every Transition MUST have both OUTGOING (from a State) and TO_STATE (to a State).
3. Use exact state names from the text.
4. 3-20 nodes total.

Output ONLY JSON: {"nodes": [...], "relations": [...]}"""


def build_user_prompt(tag, content, hints=None):
    """Build prompt with optional Step 1 structured hints."""
    hint_text = ""
    if hints and hints.get("structured_blocks"):
        blocks = hints["structured_blocks"]
        hint_parts = []
        for b in blocks:
            btype = b["block_type"]
            parsed = b.get("parsed", {})
            if btype == "state_enumeration" and parsed.get("states"):
                hint_parts.append(
                    f"- state_enumeration: {len(parsed['states'])} states "
                    f"({', '.join(parsed['states'][:15])})")
            elif btype == "parameter_list" and parsed.get("entries"):
                hint_parts.append(
                    f"- parameter_list: {len(parsed['entries'])} fields")
            elif btype == "table":
                hint_parts.append(
                    f"- table: {parsed.get('row_count','?')}x{parsed.get('col_count','?')}")
            elif btype == "rfc2119_requirements":
                hint_parts.append(
                    f"- requirements: {len(parsed.get('keywords',[]))} MUST/SHALL")
        if hint_parts:
            hint_text = "[STRUCTURED HINT] This section contains:\n" + \
                        "\n".join(hint_parts) + "\n\n"

    return f"""Section: {tag}

{hint_text}=== TEXT ===
{content[:12000]}

Extract states and transitions. Output ONLY JSON."""


def call_llm(tag, content, hints=None):
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", os.environ.get("API_KEY", "")),
        base_url=os.environ.get("OPENAI_BASE_URL", os.environ.get("BASE_URL", "")))

    try:
        resp = client.chat.completions.create(
            model="deepseek-v4-pro",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(tag, content, hints)},
            ],
            temperature=0.0, max_tokens=4096, timeout=120)
        output = resp.choices[0].message.content
    except Exception as e:
        return {"error": str(e)}

    # Parse
    try:
        m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', output, re.DOTALL)
        json_str = m.group(1) if m else output
        m2 = re.search(r'\{.*\}', json_str, re.DOTALL)
        if m2: json_str = m2.group(0)
        parsed = json.loads(json_str)
    except:
        return {"error": "JSON parse failed", "raw": output[:300] if output else "EMPTY"}

    # Validate
    nodes = parsed.get("nodes", [])
    relations = parsed.get("relations", [])
    valid_types = {"State", "Transition"}
    valid_rels = {"OUTGOING", "TO_STATE"}
    errors = []
    node_ids = set()

    for n in nodes:
        if n.get("type") not in valid_types:
            errors.append(f"Bad node type: {n.get('type')}")
        nid = n.get("id", "")
        if nid in node_ids:
            errors.append(f"Dup id: {nid}")
        node_ids.add(nid)

    for r in relations:
        if r.get("type") not in valid_rels:
            errors.append(f"Bad rel type: {r.get('type')}")
        if r.get("from") not in node_ids or r.get("to") not in node_ids:
            errors.append(f"Dangling: {r.get('from')}->{r.get('to')}")

    return {
        "extracted": {"nodes": nodes, "relations": relations},
        "validation": {"stats": {"node_count": len(nodes), "relation_count": len(relations)},
                       "errors": errors},
        "error": None,
        "section_tag": tag,
    }


def run(proto):
    # Read ALL subsections from step1_2 — no keyword filtering
    in_path = os.path.join(OUT, f"step1_2_detect_{proto}.json")
    with open(in_path, "r", encoding="utf-8") as f:
        units = json.load(f)

    print(f"{proto}: extracting all {len(units)} subsections (no keyword filter)...")

    results = []
    for i, u in enumerate(units):
        tag = u["section_tag"]
        content = u["content"]
        print(f"  [{i+1}/{len(units)}] {tag[:70]} ({len(content)}c)")
        hints = u.get("hints")
        r = call_llm(tag, content, hints)
        if r.get("error"):
            print(f"    FAILED: {r['error'][:100]}")
        else:
            s = r["validation"]["stats"]
            print(f"    {s['node_count']} nodes, {s['relation_count']} relations")
            if r["validation"]["errors"]:
                print(f"    WARNINGS: {r['validation']['errors'][:3]}")
        results.append(r)

        # Incremental save
        out_path = os.path.join(OUT, f"step2_extracted_{proto}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    total_n = sum(r["validation"]["stats"]["node_count"]
                  for r in results if not r.get("error"))
    print(f"  Done: {total_n} total nodes across {len(results)} subsections")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("proto", nargs="?", default="TCP")
    args = parser.parse_args()
    run(args.proto.upper())
