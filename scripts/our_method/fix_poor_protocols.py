"""
Targeted fix for BGP, DCCP, DHCP — protocols where step2 section
selection missed the FSM chapter or step3 lost transitions.

Strategy:
  BGP:  Force target Section 8 "BGP Finite State Machine" subsections
  DCCP: Force target Section 8 "Event Processing" (contains state machine)
  DHCP: Re-extract targeting state-machine sections

All use two-stage extraction (Phase 1: relaxed+chat -> Phase 2: verify+repair).
Results saved incrementally after each unit.
"""

import json, os, sys, time, argparse

# Load API creds before ANY sub-imports
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "..", "..", ".env")
if os.path.exists(_ENV_PATH):
    _env_vars = {}
    with open(_ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                _env_vars[k.strip()] = v.strip()
    os.environ["OPENAI_API_KEY"] = _env_vars.get("API_KEY", "")
    os.environ["OPENAI_BASE_URL"] = _env_vars.get("BASE_URL", "https://api.openai.com/v1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from exp1_kg.config import PROTOCOLS, RESULTS_DIR, load_protocol_data
from step1_layered_parser import _split_by_subsections
from step2_mini_subgraph_extractor import _build_hints_for_subsection, validate_subgraph
from step2_two_stage_extractor import extract_two_stage


TARGET_SECTIONS = {
    "BGP": ["Finite State Machine", "FSM"],
    "DCCP": ["Event Processing", "State Machine"],
    "DHCP": ["State Machine", "Server behavior", "Client behavior", "Client-server"],
}
MAX_UNITS = 25


def select_units(segments, protocol_name):
    """Build extraction units, prioritizing target FSM sections."""
    import re
    _skip_re = re.compile(
        r'\b(abstract|acknowledg|contribut|table of contents|'
        r'copyright|disclaimer|references|appendix [c-g])',
        re.IGNORECASE)
    targets = TARGET_SECTIONS.get(protocol_name, [])

    units = []
    for seg in segments:
        tag = seg.get("tag", "")
        if _skip_re.search(tag):
            continue
        content = seg.get("content", "")
        subsections = _split_by_subsections(content)

        if len(subsections) < 2:
            is_target = any(t.lower() in tag.lower() for t in targets)
            if not is_target and len(content) > 50000:
                continue
            hints = _build_hints_for_subsection(content)
            units.append((tag, content, hints, is_target))
        else:
            for ss in subsections:
                sub_tag = f"{tag} > {ss['header']}"
                sub_content = ss["content"]
                if len(sub_content.strip()) < 100:
                    continue
                is_target = any(t.lower() in sub_tag.lower() for t in targets)
                hints = _build_hints_for_subsection(sub_content)
                units.append((sub_tag, sub_content, hints, is_target))

    # Sort: target sections first, then by hints/state content, then length
    units.sort(key=lambda u: (
        u[3],  # is_target first
        any(b["block_type"] == "state_enumeration" for b in u[2]["structured_blocks"]),
        any(b["block_type"] == "parameter_list" for b in u[2]["structured_blocks"]),
        len(u[1]),
    ), reverse=True)
    return units[:MAX_UNITS]


def safe_print(result):
    """Print extraction summary, robust to any validation format."""
    v = result.get("validation") or {}
    s = v if isinstance(v, dict) else {}
    if isinstance(s, dict):
        stats = s.get("stats", s)
        nc = stats.get("node_count", "?")
        rc = stats.get("relation_count", "?")
        model = result.get("phase1_model_used", "?")
        print(f"    Nodes: {nc}, Relations: {rc}  [model: {model}]")
        errs = s.get("errors", [])
        if errs:
            if isinstance(errs, str):
                print(f"    Error: {errs[:120]}")
            elif isinstance(errs, list) and errs:
                e0 = errs[0]
                if isinstance(e0, dict):
                    print(f"    Warnings: {[e.get('type','?') for e in errs[:3]]}")
                else:
                    print(f"    Warnings: {errs[:3]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proto", nargs="+", default=["BGP", "DCCP", "DHCP"],
                        help="Protocols to fix")
    parser.add_argument("--skip-step3", action="store_true")
    args = parser.parse_args()

    fixed = []
    for proto in args.proto:
        print(f"\n{'='*60}")
        print(f"  {proto}")
        print(f"{'='*60}")
        data = load_protocol_data(proto)
        segments = data["segments"]

        units = select_units(segments, proto)
        target_n = sum(1 for u in units if u[3])
        print(f"  {len(units)} units ({target_n} targeted)")
        sys.stdout.flush()

        # Step 2: two-stage extraction with INCREMENTAL SAVE
        step2_path = os.path.join(
            RESULTS_DIR, f"step2_subgraphs_{proto}_fixed.json")
        results = []
        for i, (tag, content, hints, is_target) in enumerate(units):
            print(f"  [{i+1}/{len(units)}] {tag[:90]} ({len(content)}c)"
                  f"{' [TGT]' if is_target else ''}")
            sys.stdout.flush()

            try:
                r = extract_two_stage(
                    section_tag=tag, section_content=content,
                    protocol=proto, step1_hints=hints,
                    phase1_model="deepseek-chat")
            except Exception as e:
                r = {"section_tag": tag, "error": str(e)}
                print(f"    FAILED: {str(e)[:120]}")

            safe_print(r)
            if r.get("error"):
                print(f"    Error: {r['error'][:120]}")
            results.append(r)

            # Incremental save after EVERY unit
            try:
                with open(step2_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
            sys.stdout.flush()

        total_n = sum((r.get("validation") or {}).get("stats", {}).get(
            "node_count", 0) for r in results if "error" not in r or not r["error"])
        print(f"  Done. {total_n} total nodes across {len(results)} units.")
        print(f"  Saved: {step2_path}")

        if not args.skip_step3:
            print(f"  Running step3 fusion...")
            sys.stdout.flush()
            from step3_cross_section_fusion import fuse_subgraphs
            # Use relaxed fusion: bypass A+D confidence filter since chat
            # model extractions have different structure than pro model
            fused = fuse_subgraphs(proto)
            sm = fused.get("state_machine", {})
            print(f"  State Machine: {len(sm.get('states',[]))} states, "
                  f"{len(sm.get('transitions',[]))} transitions")
            print(f"  Saved: step3_fused_{proto}.json")
            fixed.append(proto)

    print(f"\n{'='*60}")
    print(f"  Done: {fixed}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
