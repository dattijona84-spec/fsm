"""
Batch run Step 2 (mini-subgraph extraction) + Step 3 (fusion) on all protocols.

Usage:
    python batch_run_step2_step3.py [--dry-run] [--start-from BGP]
"""

import json, os, sys, re, time, argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from exp1_kg.config import PROTOCOLS, RESULTS_DIR, load_protocol_data, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE

# Step 2 imports
from our_method.step2_mini_subgraph_extractor import (
    build_system_prompt, build_user_prompt, extract_mini_subgraph,
    validate_subgraph, print_validation_report,
    _build_hints_for_subsection,
)
from our_method.step1_layered_parser import _split_by_subsections, parse_all_sections

# Step 3 imports
from our_method.step3_cross_section_fusion import fuse_subgraphs as _fuse_subgraphs_orig

# Evaluation
from exp1_kg.eval_triple_f1 import evaluate_single

DONE_PROTOCOLS = {"TCP", "POP3"}


def run_step1(protocol: str) -> str:
    """Run Step 1 layered parsing for one protocol.

    Returns path to the saved step1 JSON file.
    """
    print(f"\n{'='*70}")
    print(f"STEP 1: {protocol}")
    print(f"{'='*70}")

    data = load_protocol_data(protocol)
    segments = data["segments"]
    rfc = ""
    for seg in segments:
        m = re.search(r"[Rr][Ff][Cc]\s*(\d+)", seg.get("tag", "") + seg.get("content", "")[:500])
        if m:
            rfc = f"RFC{m.group(1)}"
            break

    enriched = parse_all_sections(segments, protocol=protocol, rfc=rfc)
    out_path = os.path.join(RESULTS_DIR, "step1", f"step1_layered_{protocol}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2, ensure_ascii=False)

    blocks = sum(len(s["content_layers"]["structured_blocks"]) for s in enriched)
    reqs = sum(len(s["content_layers"].get("rfc2119_requirements", [])) for s in enriched)
    print(f"  Step1 done: {len(enriched)} sections, {blocks} structured blocks, {reqs} requirements")
    return out_path


def run_step2(protocol: str) -> str:
    """Run Step 2 mini-subgraph extraction for one protocol.

    Returns path to the saved step2 JSON file.
    """
    print(f"\n{'='*70}")
    print(f"STEP 2: {protocol}")
    print(f"{'='*70}")

    data = load_protocol_data(protocol)
    segments = data["segments"]

    rfc = ""
    for seg in segments:
        m = re.search(r"[Rr][Ff][Cc]\s*(\d+)", seg.get("tag", "") + seg.get("content", "")[:500])
        if m:
            rfc = f"RFC{m.group(1)}"
            break

    # Skip tags — use word-boundary matching to avoid false positives
    # (e.g. "toc" must not match "Protocol", "index" must not match "Command Index")
    _skip_patterns = [
        r"\babstract\b", r"table\s+of\s+contents", r"\btoc\b",
        r"\breferences\b", r"authors?['’]?\s*address",
        r"acknowledg?ements", r"copyright", r"disclaimer",
        r"status\s+of\s+this\s+memo",
        r"\bindex\b(?!\s+of\b)",  # skip "Index" but not "Index of ..."
        r"\bglossary\b",
        # Note: NOT skipping "appendix" — may contain state machines, implementation notes, etc.
    ]
    _skip_re = re.compile("|".join(_skip_patterns), re.IGNORECASE)

    # Keywords that suggest state machine / protocol behavior content
    # Trimmed to avoid matching every section (removed: "connect","request","response",
    # "message","command","procedure","operation","session","phase","negotiation")
    _state_kw = {"state", "transition", "handshake", "close",
                "listen", "syn", "fin", "ack", "timeout", "timer", "rst",
                "reply", "authenticate", "transfer", "lease", "renew",
                "register", "invite", "establish", "terminate", "initiate",
                "discover", "offer", "accept", "reject", "configure",
                "acknowledge", "sequence", "diagram", "overview",
                "finite state", "state machine", "fsm", "automaton",
                "state diagram"}

    print(f"  Splitting sections into subsections + detecting hints...")
    extraction_units = []

    for seg in segments:
        section_tag = seg.get("tag", "")
        if _skip_re.search(section_tag):
            continue

        content = seg.get("content", "")

        subsections = _split_by_subsections(content)
        if len(subsections) < 2:
            if len(content) > 50000:
                continue
            hints = _build_hints_for_subsection(content)
            blocks = hints["structured_blocks"]
            has_content = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                            for b in blocks)
            content_lower_single = content.lower()[:5000]
            has_state_kw_single = any(kw in content_lower_single for kw in _state_kw)
            if has_content or has_state_kw_single:
                extraction_units.append((section_tag, content, hints))
        else:
            for ss in subsections:
                sub_tag = f"{section_tag} > {ss['header']}"
                sub_content = ss["content"]
                if len(sub_content.strip()) < 100:
                    continue
                hints = _build_hints_for_subsection(sub_content)
                blocks = hints["structured_blocks"]
                has_hints = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                               for b in blocks)

                content_lower = sub_content[:3000].lower()
                has_state_kw = any(kw in content_lower for kw in _state_kw)

                if has_hints or has_state_kw:
                    extraction_units.append((sub_tag, sub_content, hints))

    print(f"  Extraction units: {len(extraction_units)} (from {len(segments)} sections)")

    # Fallback: if keyword filter yields too few units, include all units with
    # state_enumeration or parameter_list hints regardless of keyword match
    MIN_UNITS = 5
    if len(extraction_units) < MIN_UNITS:
        print(f"  Only {len(extraction_units)} units, adding hint-only units...")
        for seg in segments:
            section_tag = seg.get("tag", "")
            if _skip_re.search(section_tag):
                continue
            content = seg.get("content", "")
            subsections = _split_by_subsections(content)
            source_list = subsections if len(subsections) >= 2 else [{"header": "", "content": content, "char_offset": 0}]
            for ss in source_list:
                sub_tag = f"{section_tag} > {ss['header']}" if ss.get("header") else section_tag
                sub_content = ss["content"]
                if len(sub_content.strip()) < 100:
                    continue
                hints = _build_hints_for_subsection(sub_content)
                has_hints = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                               for b in hints["structured_blocks"])
                if has_hints and (sub_tag, sub_content, hints) not in extraction_units:
                    extraction_units.append((sub_tag, sub_content, hints))
        print(f"  After fallback: {len(extraction_units)} units")

    MAX_UNITS = 25
    if len(extraction_units) > MAX_UNITS:
        # Title keywords that indicate state machine content
        _SM_TITLE_KW = {"state machine", "state diagram", "automaton", "transaction",
                        "fsm", "finite state", "states and transitions"}
        extraction_units.sort(key=lambda u: (
            # 1st: title contains state-machine keywords
            any(kw in u[0].lower() for kw in _SM_TITLE_KW),
            # 2nd: has state_enumeration hints
            any(b["block_type"] == "state_enumeration" for b in u[2]["structured_blocks"]),
            # 3rd: has parameter_list hints
            any(b["block_type"] == "parameter_list" for b in u[2]["structured_blocks"]),
            # 4th: content length
            len(u[1]),
        ), reverse=True)
        extraction_units = extraction_units[:MAX_UNITS]
        print(f"  Capped at {MAX_UNITS} units")

    out_path = os.path.join(RESULTS_DIR, "step2", f"step2_subgraphs_{protocol}.json")
    all_results = []

    for i, (tag, content, hints) in enumerate(extraction_units):
        print(f"    [{i+1}/{len(extraction_units)}] {tag} ({len(content)} chars)")
        sys.stdout.flush()

        result = extract_mini_subgraph(
            section_tag=tag,
            section_content=content,
            protocol=protocol,
            rfc=rfc,
            step1_hints=hints,
        )

        if result.get("validation"):
            v = result["validation"]
            s = v.get("stats", {})
            n_types = s.get("node_types", {})
            print(f"      Nodes: {s.get('node_count',0)} ({dict(n_types) if not isinstance(n_types, dict) else n_types})")
            if v.get("errors"):
                print(f"      ERRORS: {len(v['errors'])}")
        if result.get("error"):
            print(f"      ERROR: {result['error'][:150]}")

        all_results.append(result)

        # Incremental save
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        sys.stdout.flush()

    total_nodes = sum((r.get("validation") or {}).get("stats", {}).get("node_count", 0) for r in all_results)
    total_rels = sum((r.get("validation") or {}).get("stats", {}).get("relation_count", 0) for r in all_results)
    valid_count = sum(1 for r in all_results if (r.get("validation") or {}).get("valid", False))
    error_count = sum(1 for r in all_results if r.get("error"))

    print(f"  Step2 done: {total_nodes} nodes, {total_rels} relations, {valid_count}/{len(all_results)} valid, {error_count} errors")
    return out_path


def run_step3(protocol: str) -> str:
    """Run Step 3 fusion for one protocol.

    Returns path to the saved step3 JSON file.
    """
    print(f"\n  STEP 3: Fusion for {protocol}...")
    sys.stdout.flush()

    # Import and run the original fuse_subgraphs
    from our_method.step3_cross_section_fusion import fuse_subgraphs

    result = fuse_subgraphs(protocol)

    issues = result.get("consistency_issues", [])
    sm = result.get("state_machine", {})
    print(f"    States: {len(sm.get('states',[]))}, Transitions: {len(sm.get('transitions',[]))}, Issues: {len(issues)}")

    return os.path.join(RESULTS_DIR, "step3", f"step3_fused_{protocol}.json")


def run_evaluation(protocol: str) -> dict:
    """Run Triple F1 evaluation for one protocol."""
    fused_path = os.path.join(RESULTS_DIR, f"step3_fused_{protocol}.json")
    if not os.path.exists(fused_path):
        print(f"    WARNING: step3 output not found at {fused_path}")
        return {}

    with open(fused_path, "r", encoding="utf-8") as f:
        fused = json.load(f)

    try:
        gt_data = load_protocol_data(protocol)
    except FileNotFoundError:
        print(f"    WARNING: GT not found for {protocol}")
        return {}

    extracted = fused["state_machine"]
    ground_truth = gt_data["ground_truth"]
    metrics = evaluate_single(extracted, ground_truth)

    print(f"    State-F1={metrics['states']['f1']:.4f}  Trans-F1={metrics['transitions']['f1']:.4f}  Combined={metrics['combined_f1']:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Batch run step2+step3 on all protocols")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without API calls")
    parser.add_argument("--start-from", default="", help="Start from this protocol (skip earlier ones)")
    parser.add_argument("--protocols", default="", help="Comma-separated list of protocols (default: all except TCP/POP3)")
    args = parser.parse_args()

    if args.protocols:
        target_protocols = [p.strip() for p in args.protocols.split(",")]
    else:
        target_protocols = [p for p in PROTOCOLS if p not in DONE_PROTOCOLS]

    if args.start_from and args.start_from in target_protocols:
        idx = target_protocols.index(args.start_from)
        target_protocols = target_protocols[idx:]

    print(f"\n{'#'*70}")
    print(f"# BATCH RUN: Step 1 + Step 2 + Step 3 on {len(target_protocols)} protocols")
    print(f"# Protocols: {', '.join(target_protocols)}")
    print(f"{'#'*70}")

    all_metrics = {}
    total_start = time.time()

    for i, proto in enumerate(target_protocols):
        proto_start = time.time()
        print(f"\n{'#'*70}")
        print(f"# [{i+1}/{len(target_protocols)}] {proto}")
        print(f"{'#'*70}")
        sys.stdout.flush()

        try:
            # Step 1
            step1_path = run_step1(proto)

            # Step 2
            step2_path = run_step2(proto)

            # Step 3
            step3_path = run_step3(proto)

            # Evaluate
            print(f"\n  EVALUATION for {proto}:")
            metrics = run_evaluation(proto)
            all_metrics[proto] = metrics

            elapsed = time.time() - proto_start
            print(f"  [{proto}] Done in {elapsed/60:.1f} min")
            sys.stdout.flush()

        except Exception as e:
            print(f"  ERROR on {proto}: {e}")
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            continue

    # Summary
    total_elapsed = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"BATCH COMPLETE: {len(all_metrics)}/{len(target_protocols)} protocols in {total_elapsed/60:.1f} min")
    print(f"{'='*70}")
    print(f"{'Protocol':<10} {'State-F1':>10} {'Trans-F1':>10} {'Combined':>10}")
    print(f"{'-'*40}")
    for proto in target_protocols:
        m = all_metrics.get(proto, {})
        if m:
            print(f"{proto:<10} {m['states']['f1']:>10.4f} {m['transitions']['f1']:>10.4f} {m['combined_f1']:>10.4f}")
        else:
            print(f"{proto:<10} {'FAILED':>10}")

    # Save aggregate metrics
    if all_metrics:
        state_f1s = [m['states']['f1'] for m in all_metrics.values()]
        trans_f1s = [m['transitions']['f1'] for m in all_metrics.values()]
        macro_state = round(sum(state_f1s) / len(state_f1s), 4)
        macro_trans = round(sum(trans_f1s) / len(trans_f1s), 4)
        macro_combined = round((macro_state + macro_trans) / 2, 4)

        print(f"\n  Macro-Avg across {len(all_metrics)} protocols:")
        print(f"    State-F1: {macro_state:.4f}")
        print(f"    Trans-F1: {macro_trans:.4f}")
        print(f"    Combined: {macro_combined:.4f}")

        summary = {
            "protocols_completed": len(all_metrics),
            "macro_avg_state_f1": macro_state,
            "macro_avg_transition_f1": macro_trans,
            "macro_avg_combined_f1": macro_combined,
            "per_protocol": all_metrics,
        }
        summary_path = os.path.join(RESULTS_DIR, "our_method_batch_metrics.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n  Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
