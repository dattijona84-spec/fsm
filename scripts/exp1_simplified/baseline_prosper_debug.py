"""
PROSPER debug — 3 chunks, full I/O saved at every step.
Only picks the FSM chunk (3.3.2) + 2 others so you can trace exactly.
"""
import json, os, sys, re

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

from exp1_kg.config import load_protocol_data
from our_method.step1_layered_parser import _split_by_subsections

OUT = os.path.join(HERE, "..", "..", "results", "exp1", "prosper_debug")
os.makedirs(OUT, exist_ok=True)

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

# ==== STEP 0: Load raw data (full) ====
print("STEP 0: Loading TCP data...")
data = load_protocol_data("TCP")

with open(os.path.join(OUT, "step0_segments_full.json"), "w", encoding="utf-8") as f:
    json.dump(data["segments"], f, indent=2, ensure_ascii=False)

with open(os.path.join(OUT, "step0_ground_truth.json"), "w", encoding="utf-8") as f:
    json.dump(data["ground_truth"], f, indent=2, ensure_ascii=False)

print(f"  Saved: step0_segments_full.json ({len(data['segments'])} sections)")
print(f"  Saved: step0_ground_truth.json ({len(data['ground_truth']['states'])} states, {len(data['ground_truth']['transitions'])} transitions)")

# ==== STEP 1: Chunk into subsections ====
print("STEP 1: Chunking...")
units = []
for seg in data["segments"]:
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

# Save all chunk tags + lengths
with open(os.path.join(OUT, "step1_chunks.json"), "w", encoding="utf-8") as f:
    json.dump([{"tag": t, "chars": len(c)} for t, c in units], f, indent=2, ensure_ascii=False)
print(f"  Saved: step1_chunks.json ({len(units)} chunks)")

# ==== PICK 3 chunks and save THEIR FULL CONTENT ====
targets = [
    ("FSM_CORE", "State Machine Overview"),
    ("HEADER_FORMAT", "Header Format"),
    ("CONNECTION", "Establishing a Connection"),
]

picked = []
for label, kw in targets:
    for tag, content in units:
        if kw in tag and (label, tag) not in [(p[1], p[2]) for p in picked]:
            picked.append((label, tag, content))
            break

if len(picked) < 3:
    # Fallback: pick first 3
    for tag, content in units[:3]:
        picked.append(("AUTO", tag, content))

for label, tag, content in picked:
    fname = label.lower().replace(" ", "_")
    # Save the raw RFC text that will be fed to LLM
    raw = f"=== {tag} ===\n\n{content}"
    with open(os.path.join(OUT, f"step2_input_{fname}.txt"), "w", encoding="utf-8") as f:
        f.write(raw)
    print(f"  Saved: step2_input_{fname}.txt ({len(content)} chars) — this is the RAW RFC text")

# ==== STEP 2: Build prompt + call LLM for each picked chunk ====
print("\nSTEP 2: Calling LLM for 3 chunks...")
from openai import OpenAI
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY", os.environ.get("API_KEY", "")),
    base_url=os.environ.get("OPENAI_BASE_URL", os.environ.get("BASE_URL", "")))

all_partials = []
for label, tag, content in picked:
    fname = label.lower().replace(" ", "_")
    prompt = PROSPER_USER_TEMPLATE.format(
        section_tag=tag, section_content=content[:15000])

    # Save the EXACT prompt sent to LLM
    with open(os.path.join(OUT, f"step2_prompt_{fname}.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== SYSTEM PROMPT ===\n{PROSPER_SYSTEM}\n\n=== USER PROMPT ({len(prompt)} chars) ===\n{prompt}")
    print(f"  Saved: step2_prompt_{fname}.txt — this is exactly what LLM receives")

    # Call LLM
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": PROSPER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0, max_tokens=4096, timeout=120)
        raw_output = resp.choices[0].message.content
    except Exception as e:
        print(f"  {label}: API FAILED — {e}")
        continue

    # Save the RAW LLM response
    with open(os.path.join(OUT, f"step2_response_raw_{fname}.txt"), "w", encoding="utf-8") as f:
        f.write(raw_output)
    print(f"  Saved: step2_response_raw_{fname}.txt ({len(raw_output)} chars) — raw LLM output")

    # Parse JSON
    try:
        m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', raw_output, re.DOTALL)
        json_str = m.group(1) if m else raw_output
        m2 = re.search(r'\{.*\}', json_str, re.DOTALL)
        if m2: json_str = m2.group(0)
        parsed = json.loads(json_str)
    except Exception as e:
        print(f"  {label}: PARSE FAILED — {e}")
        continue

    # Save the parsed JSON
    with open(os.path.join(OUT, f"step2_parsed_{fname}.json"), "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False)
    print(f"  Saved: step2_parsed_{fname}.json — {len(parsed.get('states',[]))} states, {len(parsed.get('transitions',[]))} transitions")

    all_partials.append(parsed)

# ==== STEP 3: Merge (union) ====
print("\nSTEP 3: Merging...")
all_states = []
seen_states = set()
all_trans = []
seen_trans = set()

for i, p in enumerate(all_partials):
    for s in p.get("states", []):
        key = s.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in seen_states:
            seen_states.add(key)
            all_states.append({"name": s.strip(), "from_chunk": picked[i][1][:50]})
    for t in p.get("transitions", []):
        key = (t.get("from", "").strip().lower(),
               t.get("to", "").strip().lower(),
               t.get("event", "").strip().lower())
        if key not in seen_trans:
            seen_trans.add(key)
            all_trans.append(t)

merged = {
    "states": [s["name"] for s in all_states],
    "initial_state": all_partials[0].get("initial_state", ""),
    "final_states": all_partials[0].get("final_states", []),
    "transitions": all_trans,
    "_state_sources": all_states,  # which chunk each state came from
}
with open(os.path.join(OUT, "step3_merged.json"), "w", encoding="utf-8") as f:
    json.dump(merged, f, indent=2, ensure_ascii=False)
print(f"  Saved: step3_merged.json — {len(all_states)} states, {len(all_trans)} transitions")

# ==== STEP 4: Show duplicates ====
print("\nSTEP 4: Duplicate check...")
from collections import Counter
keys = Counter()
for t in all_trans:
    k = f"{t['from'].strip()[:25]} -> {t['to'].strip()[:25]}"
    keys[k] += 1

dupes = {k: v for k, v in keys.most_common() if v > 1}
with open(os.path.join(OUT, "step4_duplicates.json"), "w", encoding="utf-8") as f:
    json.dump({"total_transitions": len(all_trans), "duplicate_from_to_pairs": dupes,
               "note": "Same transition extracted from 2+ chunks with slightly different wording = counted as separate"},
              f, indent=2, ensure_ascii=False)
print(f"  Saved: step4_duplicates.json — {len(dupes)} duplicate pairs")

print(f"\n=== ALL DONE ===")
print(f"Output folder: {OUT}")
print(f"Trace the data flow:")
print(f"  step0_segments_full.json  → 原始 RFC 文本")
print(f"  step2_input_*.txt         → 给 LLM 的原文输入")
print(f"  step2_prompt_*.txt        → 完整的 system+user prompt")
print(f"  step2_response_raw_*.txt  → LLM 的原始返回")
print(f"  step2_parsed_*.json       → 解析后的 JSON")
print(f"  step3_merged.json         → union 合并结果")
print(f"  step4_duplicates.json     → 重复转移分析")
