"""
Ablation Experiments for Experiment 1 (Section 4.2.3)

Ablation 1: Remove semantic-structural layered parsing (Section 3.3)
  → Step 2 runs WITHOUT Step 1's structured content hints.
  → System prompt (ontology) remains the same.
  → Tests contribution of content classification and hint generation.

Ablation 2: Remove ontology constraints (Section 3.4)
  → Step 2 runs with a GENERIC system prompt (no node/relation type schema).
  → Step 1 hints remain in the user prompt.
  → Tests contribution of pre-defined ontology constraints.

Pipeline for each: modified Step 2 → Step 3 fusion → Triple F1 evaluation
"""

import json
import os
import re
import sys
import copy
import argparse
from collections import Counter, defaultdict

# Path setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, ".."))

from config import RESULTS_DIR, load_protocol_data, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE
from eval_triple_f1 import evaluate_single

# Step 2 imports
from our_method.step2_mini_subgraph_extractor import (
    build_system_prompt as _orig_system_prompt,
    build_user_prompt as _orig_user_prompt,
    validate_subgraph, print_validation_report,
    _build_hints_for_subsection,
    NODE_ONTOLOGY, ALL_RELATIONS, VALID_RELATION_TYPES,
    MIN_ENTITIES, MAX_ENTITIES, MIN_RELATIONS, MAX_RELATIONS,
)

# Step 1 imports
from our_method.step1_layered_parser import _split_by_subsections

# Step 3 imports (internal pipeline functions)
from our_method.step3_cross_section_fusion import (
    deduplicate_nodes, reconcile_all, rewrite_relations,
    deduplicate_transitions, reconstruct_state_machine,
    run_consistency_checks,
)


# ============================================================================
# ABLATION 1: Modified user prompt (no structured hints)
# ============================================================================

def build_user_prompt_no_hints(
    section_tag: str,
    section_content: str,
    protocol: str = "",
    rfc: str = "",
) -> str:
    """Same as original build_user_prompt but WITHOUT Step 1 structured hints."""
    max_content_chars = 15000
    content = section_content
    if len(content) > max_content_chars:
        half = max_content_chars // 2
        content = content[:half] + f"\n\n... [{len(section_content) - max_content_chars} chars omitted] ...\n\n" + content[-half:]

    prompt = f"""Extract a knowledge graph subgraph from the following RFC section.

Protocol: {protocol or 'Unknown'}
RFC: {rfc or 'Unknown'}
Section: {section_tag}

================================================================================
SECTION CONTENT
================================================================================

{content}

================================================================================
TASK
================================================================================

Extract ALL entities (states, timers, transitions, messages, parameters, constraints,
entities, requirements) and their relations from the section above.

Remember:
- Use ONLY the 9 allowed node types and 18 allowed relation types.
- Extract {MIN_ENTITIES}-{MAX_ENTITIES} nodes and {MIN_RELATIONS}-{MAX_RELATIONS} relations.
- Bind every element to source "{section_tag}".
- Output ONLY the JSON object."""

    return prompt


# ============================================================================
# ABLATION 2: Generic system prompt (no ontology schema)
# ============================================================================

def build_system_prompt_no_ontology() -> str:
    """System prompt with type DEFINITIONS but WITHOUT strict enforcement.

    Unlike the original (which says "Use ONLY these types"), this version
    presents the ontology as GUIDANCE rather than CONSTRAINT. The LLM may
    add extra properties or slight variations but still has the type
    definitions as reference.

    This tests whether the STRICT enforcement (not the type knowledge) matters.
    """
    # Import and lightly modify the original prompt
    original = _orig_system_prompt()

    # Replace the strict enforcement language
    original = original.replace(
        "Use ONLY the following node types. Do NOT invent new types.\n\n",
        "The following node types are provided as guidance. You may add reasonable properties.\n\n"
    )
    original = original.replace(
        "Use ONLY the following relation types. Do NOT invent new relation types.\n\n",
        "The following relation types are provided as guidance.\n\n"
    )
    original = original.replace(
        "- Use ONLY the 9 allowed node types",
        "- Prefer the node types listed above when applicable"
    )
    original = original.replace(
        "- Use ONLY the listed relation types",
        "- Prefer the relation types listed above when applicable"
    )

    return original


# ============================================================================
# ABLATION 2: Relaxed validation
# ============================================================================

def validate_subgraph_relaxed(extracted: dict, section_tag: str) -> dict:
    """Relaxed validation that accepts any reasonable node/relation types.

    Unlike the original strict validation (which enforces the 9-type, 18-relation
    ontology), this only checks basic structural integrity.
    """
    errors = []
    warnings = []
    nodes = extracted.get("nodes", [])
    relations = extracted.get("relations", [])

    node_ids = set()
    for n in nodes:
        if not isinstance(n, dict):
            errors.append(f"Node is not a dict: {n}")
            continue
        nid = n.get("id")
        if not nid:
            errors.append(f"Node missing id: {n}")
            continue
        if nid in node_ids:
            errors.append(f"Duplicate node id: {nid}")
            continue
        node_ids.add(nid)
        if "type" not in n:
            errors.append(f"Node {nid} missing type")
        if "properties" not in n:
            warnings.append(f"Node {nid} missing properties")

    rel_ids = set()
    for r in relations:
        if not isinstance(r, dict):
            errors.append(f"Relation is not a dict: {r}")
            continue
        rid = r.get("id")
        if not rid:
            errors.append(f"Relation missing id: {r}")
            continue
        if rid in rel_ids:
            errors.append(f"Duplicate relation id: {rid}")
            continue
        rel_ids.add(rid)
        if r.get("from") not in node_ids:
            errors.append(f"Relation {rid}: 'from' node {r.get('from')} not found")
        if r.get("to") not in node_ids:
            errors.append(f"Relation {rid}: 'to' node {r.get('to')} not found")
        if "type" not in r:
            errors.append(f"Relation {rid} missing type")

    stats = {
        "node_count": len(nodes),
        "relation_count": len(relations),
        "node_types": dict(Counter(n.get("type", "?") for n in nodes)),
        "relation_types": dict(Counter(r.get("type", "?") for r in relations)),
        "error_count": len(errors),
        "warning_count": len(warnings),
    }

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
        "error_count": len(errors),
        "warning_count": len(warnings),
    }


# ============================================================================
# MODIFIED STEP 2 EXTRACTION
# ============================================================================

def _extract_json(response: str) -> dict:
    """Robust JSON extraction from LLM output with repair for common errors."""
    # Try markdown fence
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        # Try to find first { ... } block
        m = re.search(r"\{.*\}", response, re.DOTALL)
        if m:
            text = m.group(0)
        else:
            text = response

    # First try strict parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Repair common LLM JSON errors
    repaired = _repair_json(text)
    return json.loads(repaired)


def _repair_json(text: str) -> str:
    """Repair common LLM JSON formatting errors.

    Handles:
    1. Missing closing quotes on string values
    2. Missing commas between adjacent key-value pairs
    """
    lines = text.split("\n")
    repaired_lines = []

    def _next_nonempty(idx):
        """Return index and stripped content of next non-empty line."""
        for j in range(idx + 1, len(lines)):
            s = lines[j].strip()
            if s:
                return j, s
        return -1, ""

    for i, line in enumerate(lines):
        stripped = line.rstrip()

        if not stripped.strip():
            continue

        # Fix unclosed strings
        quote_count = stripped.count('"')
        if quote_count % 2 != 0:
            if '": "' in stripped:
                stripped = stripped + '"'

        # Check if comma needed before next non-empty content line
        next_idx, next_line = _next_nonempty(i)
        if next_idx > 0 and next_line:
            if (not stripped.rstrip().endswith(",") and
                not stripped.rstrip().endswith("{") and
                not stripped.rstrip().endswith("[") and
                not next_line.startswith("}") and
                not next_line.startswith("]")):

                last_char = stripped.rstrip()[-1]
                first_char = next_line[0]
                if last_char in ('"', '}', ']') and first_char in ('"', '{', '['):
                    stripped = stripped + ","
                elif last_char.isdigit() and first_char == '"':
                    stripped = stripped + ","
                elif last_char in ('e', 'l') and first_char == '"':  # true, false, null
                    stripped = stripped + ","

        repaired_lines.append(stripped)

    return "\n".join(repaired_lines)


def extract_mini_subgraph_ablation(
    section_tag: str,
    section_content: str,
    protocol: str = "",
    rfc: str = "",
    step1_hints: dict | None = None,
    use_ontology: bool = True,
    dry_run: bool = False,
) -> dict:
    """Extract a mini-subgraph with configurable ablation settings.

    Args:
        use_ontology: If True, use full ontology system prompt (Ablation 1).
                      If False, use generic system prompt (Ablation 2).
        step1_hints: If None, skip structured hints (Ablation 1).
                     If provided, include hints (Ablation 2, original).
    """
    # Select system prompt
    if use_ontology:
        system_prompt = _orig_system_prompt()
    else:
        system_prompt = build_system_prompt_no_ontology()

    # Select user prompt
    if step1_hints is not None:
        user_prompt = _orig_user_prompt(
            section_tag, section_content,
            protocol=protocol, rfc=rfc, step1_hints=step1_hints,
        )
    else:
        user_prompt = build_user_prompt_no_hints(
            section_tag, section_content,
            protocol=protocol, rfc=rfc,
        )

    result = {
        "section_tag": section_tag,
        "prompt_length": len(user_prompt),
        "extracted": None,
        "validation": None,
        "error": None,
    }

    if dry_run:
        result["system_prompt_preview"] = system_prompt[:500]
        result["user_prompt_preview"] = user_prompt[:500]
        return result

    # Call LLM (with retry for empty responses)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            max_tok = 16384  # same for both modes now
            # Use JSON mode when ontology is relaxed (ablation 2) to prevent
            # malformed JSON from the less-constrained prompt
            extra_kwargs = {}
            if not use_ontology:
                extra_kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=msgs,
                temperature=LLM_TEMPERATURE if attempt == 0 else 0.3,
                max_tokens=max_tok,
                timeout=120,
                **extra_kwargs,
            )
            response = resp.choices[0].message.content
            if response and response.strip():
                break
            print(f"  WARNING: Empty response (attempt {attempt+1}/{max_retries})")
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  WARNING: LLM error (attempt {attempt+1}/{max_retries}): {e}")
                import time
                time.sleep(5)
            else:
                result["error"] = f"LLM call failed after {max_retries} attempts: {e}"
                return result
    else:
        result["error"] = f"LLM returned empty response after {max_retries} attempts"
        return result

    # Extract JSON
    try:
        extracted = _extract_json(response)
    except Exception as e:
        result["error"] = f"JSON parse failed: {e}\nResponse preview: {response[:300]}"
        return result

    result["extracted"] = extracted

    # Validate (relaxed for ablation 2)
    if use_ontology:
        validation = validate_subgraph(extracted, section_tag)
    else:
        validation = validate_subgraph_relaxed(extracted, section_tag)
    result["validation"] = validation

    return result


# ============================================================================
# STEP 3 FUSION (with custom input path)
# ============================================================================

def fuse_ablation_subgraphs(step2_path: str, protocol: str) -> dict:
    """Run Step 3 fusion pipeline on ablation step2 output.

    Same as step3_cross_section_fusion.fuse_subgraphs() but reads from a
    custom input path instead of the standard naming convention.
    """
    print(f"\n{'='*70}")
    print(f"Step 3: Cross-Section Subgraph Fusion — {protocol} [Ablation]")
    print(f"{'='*70}")

    # Load from custom path
    with open(step2_path, "r", encoding="utf-8") as f:
        all_entries = json.load(f)

    # Filter out failed entries (where extracted is None due to JSON parse error, etc.)
    subgraphs = [e for e in all_entries if e.get("extracted") is not None]
    skipped = len(all_entries) - len(subgraphs)
    print(f"\nLoaded {len(subgraphs)} valid subgraphs from {os.path.basename(step2_path)} ({skipped} skipped due to errors)")

    if len(subgraphs) == 0:
        raise RuntimeError("No valid subgraphs to fuse — all extraction units failed")

    total_local_nodes = sum(len(sg["extracted"]["nodes"]) for sg in subgraphs)
    total_local_relations = sum(len(sg["extracted"].get("relations", [])) for sg in subgraphs)
    print(f"  Local nodes: {total_local_nodes}  |  Local relations: {total_local_relations}")

    # Deduplicate nodes
    global_merged, id_mapping = deduplicate_nodes(subgraphs)
    print(f"\n[1] Node deduplication: {total_local_nodes} local → {len(global_merged)} unique")

    # Reconcile properties
    global_nodes = reconcile_all(global_merged)
    print(f"[2] Property reconciliation: complete")
    type_counts = Counter(n["type"] for n in global_nodes)
    print(f"    Global node types: {dict(type_counts)}")

    # Rewrite relations
    global_relations = rewrite_relations(subgraphs, id_mapping)
    print(f"\n[3] Relation rewriting: {total_local_relations} local → {len(global_relations)} unique")

    # Deduplicate transitions
    global_nodes, global_relations, removed_trans = deduplicate_transitions(global_nodes, global_relations)
    if removed_trans > 0:
        print(f"[4] Transition dedup: removed {removed_trans} duplicate transitions")
    else:
        print(f"[4] Transition dedup: no duplicates found")

    # Reconstruct state machine
    state_machine = reconstruct_state_machine(global_nodes, global_relations)
    print(f"\n[5] State machine reconstruction:")
    print(f"    States: {len(state_machine['states'])} → {state_machine['states']}")
    print(f"    Initial: {state_machine['initial_state']}")
    print(f"    Final: {state_machine['final_states']}")
    print(f"    Transitions: {len(state_machine['transitions'])}")

    # Consistency checks
    issues = run_consistency_checks(state_machine, global_nodes, global_relations)
    print(f"\n[6] Consistency checks: {len(issues)} issue(s)")
    for issue in issues:
        print(f"    {'ERROR' if 'ERROR' in issue or not issue.startswith('Warning') else 'WARNING'}: {issue}")

    result = {
        "protocol": protocol,
        "nodes": global_nodes,
        "relations": global_relations,
        "state_machine": state_machine,
        "consistency_issues": issues,
        "stats": {
            "subgraphs_in": len(subgraphs),
            "local_nodes_in": total_local_nodes,
            "global_nodes_out": len(global_nodes),
            "local_relations_in": total_local_relations,
            "global_relations_out": len(global_relations),
            "states": len(state_machine["states"]),
            "transitions": len(state_machine["transitions"]),
            "issues": len(issues),
        },
    }

    out_path = os.path.join(RESULTS_DIR, f"step3_fused_{protocol}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved fused graph to: {out_path}")

    return result


# ============================================================================
# MAIN ABLATION RUNNER
# ============================================================================

def run_ablation(
    protocol: str = "TCP",
    mode: str = "ablation1",
    dry_run: bool = False,
) -> dict:
    """Run a complete ablation experiment: step2 → step3 → evaluate.

    Args:
        protocol: Protocol name (default: TCP).
        mode: "ablation1" (no layered parsing) or "ablation2" (no ontology).
        dry_run: If True, show prompts without calling LLM.

    Returns:
        Evaluation metrics dict.
    """
    use_hints = (mode != "ablation1")
    use_ontology = (mode != "ablation2")

    mode_label = {
        "ablation1": "Ablation 1: No Layered Parsing",
        "ablation2": "Ablation 2: No Ontology Constraints",
    }.get(mode, mode)

    print(f"\n{'#'*70}")
    print(f"# {mode_label}")
    print(f"# Protocol: {protocol}")
    print(f"# Hints: {use_hints}  |  Ontology: {use_ontology}")
    print(f"{'#'*70}")

    # --- Step 2: Modified Extraction ---
    print(f"\n{'='*70}")
    print(f"Step 2: Modified Mini-Subgraph Extraction")
    print(f"{'='*70}")

    data = load_protocol_data(protocol)
    segments = data["segments"]

    # Detect RFC number
    rfc = ""
    for seg in segments:
        m = re.search(r"[Rr][Ff][Cc]\s*(\d+)", seg.get("tag", "") + seg.get("content", "")[:500])
        if m:
            rfc = f"RFC{m.group(1)}"
            break

    # Skip boilerplate
    _skip_tags = {
        "abstract", "table of contents", "toc", "references",
        "authors' addresses", "acknowledgements", "acknowledgments",
        "copyright", "disclaimer", "status of this memo",
        "index", "glossary", "appendices",
    }

    # Build extraction units (same as original step2)
    print(f"\nSplitting sections into subsections + detecting hints...")
    extraction_units = []

    for seg in segments:
        section_tag = seg.get("tag", "")
        tag_lower = section_tag.lower().strip()
        if any(skip in tag_lower for skip in _skip_tags):
            continue

        content = seg.get("content", "")
        subsections = _split_by_subsections(content)

        if len(subsections) < 2:
            if len(content) > 20000:
                continue
            # Build hints only if needed (for ablation2 or dry run inspection)
            hints = _build_hints_for_subsection(content) if use_hints else None
            blocks = hints["structured_blocks"] if hints else []
            has_content = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                            for b in blocks)
            if has_content or "state" in content.lower()[:2000]:
                extraction_units.append((section_tag, content, hints))
        else:
            for ss in subsections:
                sub_tag = f"{section_tag} > {ss['header']}"
                sub_content = ss["content"]
                if len(sub_content.strip()) < 100:
                    continue
                hints = _build_hints_for_subsection(sub_content) if use_hints else None
                blocks = hints["structured_blocks"] if hints else []
                has_hints = any(b["block_type"] in ("state_enumeration", "parameter_list", "table")
                               for b in blocks) if blocks else False

                content_lower = sub_content[:3000].lower()
                _state_kw = {"state", "transition", "connect", "handshake", "close",
                            "listen", "syn", "fin", "ack", "timeout", "timer", "rst"}
                has_state_kw = any(kw in content_lower for kw in _state_kw)

                if has_hints or has_state_kw:
                    extraction_units.append((sub_tag, sub_content, hints))

    print(f"Extraction units: {len(extraction_units)} (from {len(segments)} sections)")

    # Cap at 15 most relevant units
    MAX_UNITS = 15
    if len(extraction_units) > MAX_UNITS:
        extraction_units.sort(key=lambda u: (
            (any(b["block_type"] == "state_enumeration" for b in u[2]["structured_blocks"])
             if u[2] and u[2].get("structured_blocks") else False),
            (any(b["block_type"] == "parameter_list" for b in u[2]["structured_blocks"])
             if u[2] and u[2].get("structured_blocks") else False),
            len(u[1]),
        ), reverse=True)
        extraction_units = extraction_units[:MAX_UNITS]
        print(f"Capped at {MAX_UNITS} most relevant units")

    if dry_run:
        print("\nDRY RUN — showing first 3 extraction units:")
        for i, (tag, content, hints) in enumerate(extraction_units[:3]):
            has_hints = bool(hints and hints.get("structured_blocks"))
            print(f"  [{i+1}] {tag} | {len(content)} chars | hints: {has_hints}")
        print("\nDRY RUN complete. No API calls made.")
        return {}

    # Save step2 output to ablation-specific file
    step2_out = os.path.join(RESULTS_DIR, f"{mode}_step2_{protocol}.json")
    all_results = []

    for i, (tag, content, hints) in enumerate(extraction_units):
        print(f"\n  [{i+1}/{len(extraction_units)}] {tag} ({len(content)} chars)")
        sys.stdout.flush()

        result = extract_mini_subgraph_ablation(
            section_tag=tag,
            section_content=content,
            protocol=protocol,
            rfc=rfc,
            step1_hints=hints,
            use_ontology=use_ontology,
            dry_run=False,
        )

        if result["validation"]:
            print_validation_report(result["validation"], tag)
        if result["error"]:
            print(f"  ERROR: {result['error'][:200]}")
        sys.stdout.flush()

        all_results.append(result)

        # Incremental save
        with open(step2_out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Step 2 aggregate stats
    total_nodes = sum((r.get("validation") or {}).get("stats", {}).get("node_count", 0) for r in all_results)
    total_rels = sum((r.get("validation") or {}).get("stats", {}).get("relation_count", 0) for r in all_results)
    valid_count = sum(1 for r in all_results if (r.get("validation") or {}).get("valid", False))
    error_count = sum(1 for r in all_results if r.get("error"))

    print(f"\n{'='*70}")
    print(f"Step 2 Aggregate: {total_nodes} nodes, {total_rels} relations across {len(all_results)} units")
    print(f"Valid: {valid_count}/{len(all_results)}  |  Errors: {error_count}")
    if len(all_results) > 0:
        print(f"Average: {total_nodes/max(1,len(all_results)):.1f} nodes/unit, {total_rels/max(1,len(all_results)):.1f} relations/unit")
    print(f"Saved: {step2_out}")

    # --- Step 3: Fusion ---
    print(f"\n{'='*70}")
    print(f"Step 3: Fusion (using ablation step2 output)")
    print(f"{'='*70}")

    fused = fuse_ablation_subgraphs(step2_out, protocol)

    # Rename step3 output to ablation-specific name
    step3_standard = os.path.join(RESULTS_DIR, f"step3_fused_{protocol}.json")
    step3_out = os.path.join(RESULTS_DIR, f"step3_fused_{mode}_{protocol}.json")
    if os.path.exists(step3_standard):
        os.replace(step3_standard, step3_out)
        print(f"Renamed: {os.path.basename(step3_standard)} → {os.path.basename(step3_out)}")

    # --- Evaluation ---
    print(f"\n{'='*70}")
    print(f"Evaluation: Triple F1 against Ground Truth")
    print(f"{'='*70}")

    ground_truth = data["ground_truth"]
    extracted = fused["state_machine"]
    metrics = evaluate_single(extracted, ground_truth)

    print(f"\n  {protocol} {mode_label} — Triple F1 Results:")
    print(f"  {'-'*50}")
    print(f"  States:")
    print(f"    Extracted: {len(extracted['states'])}  GT: {len(ground_truth['states'])}")
    print(f"    Precision: {metrics['states']['precision']:.4f}")
    print(f"    Recall:    {metrics['states']['recall']:.4f}")
    print(f"    F1:        {metrics['states']['f1']:.4f}")
    print(f"  Transitions:")
    print(f"    Extracted: {len(extracted['transitions'])}  GT: {len(ground_truth['transitions'])}")
    print(f"    Precision: {metrics['transitions']['precision']:.4f}")
    print(f"    Recall:    {metrics['transitions']['recall']:.4f}")
    print(f"    F1:        {metrics['transitions']['f1']:.4f}")
    print(f"  Combined F1: {metrics['combined_f1']:.4f}")

    # Save evaluation metrics
    metrics_out = os.path.join(RESULTS_DIR, f"{mode}_metrics_{protocol}.json")
    eval_result = {
        "mode": mode,
        "mode_label": mode_label,
        "protocol": protocol,
        "use_hints": use_hints,
        "use_ontology": use_ontology,
        "metrics": metrics,
        "step2_nodes": total_nodes,
        "step2_relations": total_rels,
        "step2_units": len(all_results),
        "step3_nodes": fused["stats"]["global_nodes_out"],
        "step3_states": fused["stats"]["states"],
        "step3_transitions": fused["stats"]["transitions"],
    }
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2, ensure_ascii=False)
    print(f"\nMetrics saved to: {metrics_out}")

    return eval_result


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Ablation Experiments for Experiment 1 (Section 4.2.3)"
    )
    parser.add_argument(
        "--mode", "-m",
        required=True,
        choices=["ablation1", "ablation2", "both"],
        help="Ablation mode: ablation1 (no layered parsing), ablation2 (no ontology), or both"
    )
    parser.add_argument(
        "--protocol", "-p",
        default="TCP",
        help="Protocol to run on (default: TCP)"
    )
    parser.add_argument(
        "--dry-run", "-d",
        action="store_true",
        help="Show prompts without calling LLM"
    )
    args = parser.parse_args()

    modes = ["ablation1", "ablation2"] if args.mode == "both" else [args.mode]

    all_results = {}
    for mode in modes:
        try:
            result = run_ablation(
                protocol=args.protocol,
                mode=mode,
                dry_run=args.dry_run,
            )
            all_results[mode] = result
        except Exception as e:
            print(f"\nERROR running {mode}: {e}")
            import traceback
            traceback.print_exc()

    # Print comparison table if both completed
    if len(all_results) >= 1:
        print(f"\n{'='*70}")
        print("ABLATION COMPARISON SUMMARY")
        print(f"{'='*70}")
        print(f"{'Method':<35} {'State-F1':>10} {'Trans-F1':>10} {'Combined':>10}")
        print(f"{'-'*65}")
        # Our Method (reference)
        print(f"{'Our Method (full)':<35} {'0.9167':>10} {'0.4762':>10} {'0.6965':>10}")
        for mode in ["ablation1", "ablation2"]:
            if mode in all_results and all_results[mode]:
                m = all_results[mode].get("metrics")
                if m:
                    label = all_results[mode]["mode_label"]
                    print(f"{label:<35} {m['states']['f1']:>10.4f} {m['transitions']['f1']:>10.4f} {m['combined_f1']:>10.4f}")
                else:
                    label = all_results[mode].get("mode_label", mode)
                    print(f"{label:<35} {'(dry-run)':>10}")
        # Baselines
        print(f"{'Baseline 1 (E2E LLM)':<35} {'0.8182':>10} {'0.1235':>10} {'0.4708':>10}")
        print(f"{'Baseline 2 (RAG)':<35} {'0.0000':>10} {'0.0000':>10} {'0.0000':>10}")


if __name__ == "__main__":
    main()
