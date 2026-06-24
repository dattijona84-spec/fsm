"""
Original PSMBench script.py — minimally adapted for DeepSeek API.

99% identical to https://github.com/Zilinlin/RFC_PSM_Benchmark
Only change: call_ollama() → call_deepseek() (Ollama localhost → DeepSeek API)

Usage:
    python psmbench_original_adapted.py TCP
    python psmbench_original_adapted.py --all
"""

import re
import json
from typing import Optional, Any, Union, List
import glob
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..")
DS_DIR = os.path.join(HERE, "..", "..", "..", "datasets", "psmbench")
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, DS_DIR)  # for original prompt_generation.py

# Load API key
_ENV_PATH = os.path.join(HERE, "..", "..", "..", "..", ".env")
if os.path.exists(_ENV_PATH):
    with open(_ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("API_KEY", ""))

from openai import OpenAI

# Prompt templates — imported from original PSMBench file
from prompt_generation import build_fsm_extraction_prompt, build_fsm_combination_prompt


# ============================================================
# ONLY CHANGE from original: API layer
# ============================================================

_client = None

def call_llm(model, prompt, temperature=0.0, max_tokens=10000):
    """DeepSeek API adapter — replacement for original call_ollama()."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", os.environ.get("API_KEY", "")),
            base_url=os.environ.get("OPENAI_BASE_URL", os.environ.get("BASE_URL", "")))
    resp = _client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=300,
    )
    return resp.choices[0].message.content


def default_model_name() -> str:
    """Use the configured project model by default for fair local comparisons."""
    return (
        os.environ.get("MODEL_NAME")
        or os.environ.get("LLM_MODEL")
        or "deepseek-v4-pro"
    )


# ============================================================
# BELOW: IDENTICAL to original PSMBench script.py
# (only call_ollama → call_llm, verbosity adjustments)
# ============================================================

# ── JSON extraction (EXACT original) ────────────────────────────────

def extract_json_content(response: str) -> Optional[str]:
    pattern = re.compile(r'<json>(.*?)</json>', re.DOTALL | re.IGNORECASE)
    m = pattern.search(response)
    if m:
        inner = m.group(1).strip()
        if inner and inner.lower() != "none":
            return inner
    # Truncated output: <json> present but </json> missing (API token limit)
    if response.strip().startswith('<json>'):
        inner = response.strip()[6:].strip()
        if inner and inner.lower() != "none":
            last_brace = inner.rfind('}')
            if last_brace > 0:
                inner = inner[:last_brace+1]
            brace_count = inner.count('{') - inner.count('}')
            bracket_count = inner.count('[') - inner.count(']')
            inner += ']' * bracket_count + '}' * brace_count
            return inner
    return None

def parse_json_from_response(response: str) -> Union[Any, None]:
    json_text = extract_json_content(response)
    if json_text is None:
        return None
    try:
        return json.loads(json_text)
    except json.JSONDecodeError as e:
        return json_text  # Return raw text if parsing fails


# ── Data loading (adapted for our file layout) ─────────────────────

def load_protocol_data(name):
    """Load PSMBench data from our local datasets directory."""
    proto_dir = os.path.join(HERE, "..", "..", "..", "datasets", "psmbench", name)
    seg_files = glob.glob(os.path.join(proto_dir, "*_segments.json"))
    if not seg_files:
        raise FileNotFoundError(f"No segments file in {proto_dir}")
    return json.load(open(seg_files[0]))


# ── Workflow (EXACT original) ─────────────────────────────────────

def process_protocol(protocol_name, model, verbose=True, out_root=None):
    """Original PSMBench process_protocol. Only call_ollama → call_llm."""
    segments = load_protocol_data(protocol_name)
    # PSMBench segment format: list of {"tag": ..., "content": ...}
    if isinstance(segments, dict):
        segments = segments.get("segments", [])

    partials = []
    sections = []

    if out_root is None:
        out_dir = os.path.join(HERE, "..", "..", "..", "results", "exp1", "psmbench_repro", protocol_name)
    else:
        out_dir = os.path.join(out_root, protocol_name)
    os.makedirs(out_dir, exist_ok=True)

    for idx, seg in enumerate(segments, start=1):
        tag, content = seg["tag"], seg["content"]
        prompt = build_fsm_extraction_prompt(
            protocol_name=protocol_name,
            section_title=tag,
            section_text=content
        )

        if verbose:
            print(f"\n--- Section {idx}/{len(segments)}: {tag} ---")

        resp = call_llm(model, prompt, temperature=0.0, max_tokens=10000)

        sections.append({
            "tag": tag,
            "prompt": prompt,
            "response": resp,
        })
        partials.append(resp)

        # Incremental save (not in original, for crash resilience)
        with open(os.path.join(out_dir, "stage1_responses.json"), "w", encoding="utf-8") as f:
            json.dump({"protocol": protocol_name, "model": model,
                       "sections": sections}, f, indent=2, ensure_ascii=False)

    # combine step
    combine_prompt = build_fsm_combination_prompt(partial_fsms=partials)

    final_resp = call_llm(model, combine_prompt, temperature=0.0, max_tokens=16384)
    if verbose:
        print("\nCOMBINED RAW RESPONSE:\n", final_resp)

    final_fsm = parse_json_from_response(final_resp)
    if verbose:
        print("FINAL MERGED FSM:\n", json.dumps(final_fsm, indent=2))

    out = {
        "protocol": protocol_name,
        "model": model,
        "sections": sections,
        "final_response": final_resp,
        "final_fsm": final_fsm
    }
    outfile = os.path.join(out_dir, f"{protocol_name}_{model}_output.json")
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    if verbose:
        print(f"\n► saved full output to {outfile}")

    return outfile


# ── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Original PSMBench script adapted for DeepSeek")
    parser.add_argument("protocols", nargs="*", default=["TCP"],
                        help="Protocol names (default: TCP)")
    parser.add_argument("--all", action="store_true", help="Run all 14 protocols")
    parser.add_argument("--model", default=default_model_name(), help="Model name")
    parser.add_argument("--out-root", default="", help="Optional output root directory")
    args = parser.parse_args()

    protocols = ["DCCP","DHCP", "FTP", "IMAP",
                 "NNTP", "POP3", "RTSP", "SIP", "SMTP", "TCP",
                 "MQTT", "PPP", "PPTP", "BGP"]

    targets = protocols if args.all else args.protocols

    for d in targets:
        process_protocol(
            d,
            args.model,
            verbose=True,
            out_root=args.out_root or None,
        )
