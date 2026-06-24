"""
Experiment 2 — Evaluation Metrics (Section 4.3.3)

Implements four evaluation dimensions:
1. HPC: Hard Parameter Consistency — are protocol parameters correct?
2. CVR: Constraint Violation Rate — do test cases violate known constraints?
3. Coverage: Test coverage across three intent categories
4. Human Evaluation: Likert-5 skeleton for expert scoring
"""

import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    RESULTS_DIR, PROTOCOLS, PROTOCOL_CONSTRAINTS,
    derive_ground_truth_test_cases,
)

# --- Known hard parameters per protocol (extend as needed) ---
PROTOCOL_HARD_PARAMS = {
    "TCP": {
        "port_numbers": [80, 443, 22, 21, 25, 53],
        "timer_values": {"2MSL": "120s", "RTO_min": "1s", "keepalive": "7200s"},
        "field_sizes": {"MSS": "536-1460", "window": "65535"},
        "message_types": ["SYN", "SYN-ACK", "ACK", "FIN", "RST", "PSH", "URG"],
    },
    "BGP": {
        "port_numbers": [179],
        "timer_values": {"hold_time": "180s", "keepalive": "60s", "connect_retry": "120s"},
        "message_types": ["OPEN", "UPDATE", "NOTIFICATION", "KEEPALIVE", "ROUTE-REFRESH"],
    },
    "DHCP": {
        "port_numbers": [67, 68],
        "timer_values": {"lease_time": "86400s", "T1": "43200s", "T2": "75600s"},
        "message_types": ["DISCOVER", "OFFER", "REQUEST", "ACK", "NAK", "RELEASE", "DECLINE", "INFORM"],
    },
}

# Default empty params for protocols without explicit definitions
DEFAULT_HARD_PARAMS = {
    "port_numbers": [],
    "timer_values": {},
    "field_sizes": {},
    "message_types": [],
}


def get_hard_params(protocol: str) -> dict:
    """Get hard parameter definitions, with defaults for undefined protocols."""
    return PROTOCOL_HARD_PARAMS.get(protocol, DEFAULT_HARD_PARAMS)


# ═══════════════════════════════════════════════════════════════════
# Metric 1: Hard Parameter Consistency (HPC)
# HPC(T) = |S| / |T|  where S ⊆ T, T = all hard params in generated cases
# ═══════════════════════════════════════════════════════════════════

def extract_params_from_test_case(tc: dict) -> dict:
    """Extract hard parameter mentions from a single test case."""
    # Flatten the test case into a single text blob for pattern matching
    parts = []
    parts.extend(tc.get("preconditions", []))
    for step in tc.get("test_steps", []):
        parts.append(step.get("action", ""))
        parts.append(step.get("expected_reaction", ""))
    parts.append(tc.get("expected_result", ""))
    text = " ".join(parts).lower()

    params = {
        "port_numbers": [],
        "timer_values": [],
        "message_types": [],
    }

    # Extract port numbers (e.g., "port 13400", "port 80", ":80")
    port_matches = re.findall(r"(?:port\s*)?\b(\d{1,5})\b(?!\s*(?:seconds|ms|s|min|hour|step))", text)
    params["port_numbers"] = [int(p) for p in port_matches if 1 <= int(p) <= 65535]

    # Extract timer values (e.g., "2MSL", "120s", "timeout=...")
    timer_matches = re.findall(r"(?:timeout|timer|wait)[\s=]*(\d+)\s*(s|ms|min|seconds|minutes)?", text)
    params["timer_values"] = [f"{v}{u}" if u else v for v, u in timer_matches]

    # Extract message types (protocol-specific, heuristic)
    msg_patterns = [
        r"\b(SYN|SYN-ACK|ACK|FIN|RST|PSH|URG)\b",
        r"\b(OPEN|UPDATE|NOTIFICATION|KEEPALIVE)\b",
        r"\b(DISCOVER|OFFER|REQUEST|NAK|RELEASE)\b",
    ]
    for pat in msg_patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        params["message_types"].extend([m.upper() for m in matches])

    return params


def compute_hpc(generated_cases: list, protocol: str) -> dict:
    """Compute Hard Parameter Consistency.

    For each generated test case, check whether its mentioned parameters
    are consistent with the protocol's known hard parameters.
    """
    known = get_hard_params(protocol)
    total_params = 0
    consistent_params = 0
    violations = []

    for tc in generated_cases:
        extracted = extract_params_from_test_case(tc)

        # Check port numbers
        for port in extracted["port_numbers"]:
            total_params += 1
            if port in known.get("port_numbers", []):
                consistent_params += 1
            else:
                violations.append({
                    "test_id": tc.get("test_id", "?"),
                    "param_type": "port",
                    "found": port,
                    "expected": known.get("port_numbers", []),
                })

        # Check message types
        for msg in extracted["message_types"]:
            total_params += 1
            if msg in [m.upper() for m in known.get("message_types", [])]:
                consistent_params += 1
            else:
                violations.append({
                    "test_id": tc.get("test_id", "?"),
                    "param_type": "message_type",
                    "found": msg,
                    "expected": known.get("message_types", []),
                })

    hpc = consistent_params / total_params if total_params > 0 else 1.0
    return {
        "HPC": round(hpc, 4),
        "total_params": total_params,
        "consistent_params": consistent_params,
        "violations": violations,
    }


# ═══════════════════════════════════════════════════════════════════
# Metric 2: Constraint Violation Rate (CVR)
# CVR(U) = |V| / |U|  where U = all generated cases, V = violating cases
# ═══════════════════════════════════════════════════════════════════

def check_constraints(tc: dict, constraints: list) -> list:
    """Check a single test case against protocol hard constraints.

    Uses keyword-based rule matching. A test case VIOLATES a constraint if
    its steps/preconditions contradict the constraint's prescription.
    """
    # Flatten test case
    parts = []
    parts.extend(tc.get("preconditions", []))
    for step in tc.get("test_steps", []):
        parts.append(step.get("action", ""))
        parts.append(step.get("expected_reaction", ""))
    parts.append(tc.get("expected_result", ""))
    text = " ".join(parts).lower()

    violations = []
    for constraint in constraints:
        # Simple heuristic: check for contradictory patterns
        # This is a rule-engine skeleton — real implementation would use
        # more sophisticated NLP or formal verification.

        # Example: "必须先建立连接才能传输数据"
        # Violation: test case transmits data without prior connection setup
        if "建立连接" in constraint and "才能传输" in constraint:
            if ("send" in text or "transmit" in text or "data" in text) and \
               ("syn" not in text and "connect" not in text and "handshake" not in text and "establish" not in text):
                violations.append(constraint)

        # Example: "FIN_WAIT-2必须在收到FIN后才能进入TIME-WAIT"
        if "fin_wait-2" in constraint.lower() and "time-wait" in constraint.lower():
            if "fin_wait-2" in text and "time-wait" in text:
                if "receive fin" not in text and "recv fin" not in text:
                    violations.append(constraint)

    return violations


def compute_cvr(generated_cases: list, protocol: str) -> dict:
    """Compute Constraint Violation Rate."""
    constraints = PROTOCOL_CONSTRAINTS.get(protocol, [])
    if not constraints:
        return {"CVR": 0.0, "total_cases": len(generated_cases), "violating_cases": 0, "details": []}

    violating_cases = []
    for tc in generated_cases:
        tc_violations = check_constraints(tc, constraints)
        if tc_violations:
            violating_cases.append({
                "test_id": tc.get("test_id", "?"),
                "violations": tc_violations,
            })

    cvr = len(violating_cases) / len(generated_cases) if generated_cases else 0.0
    return {
        "CVR": round(cvr, 4),
        "total_cases": len(generated_cases),
        "violating_cases": len(violating_cases),
        "details": violating_cases,
    }


# ═══════════════════════════════════════════════════════════════════
# Metric 3: Test Coverage Sufficiency (Section 4.3.3 #3)
# ═══════════════════════════════════════════════════════════════════

def compute_coverage(generated_cases: list, ground_truth_cases: list, protocol: str) -> dict:
    """Compute coverage across three intent categories.

    For each ground truth transition (which represents a "must-cover" scenario),
    check if any generated test case covers it.
    """
    coverage = {
        "connectivity": {"gt_count": 0, "covered": 0, "coverage_rate": 0.0},
        "boundary": {"gt_count": 0, "covered": 0, "coverage_rate": 0.0},
        "timing": {"gt_count": 0, "covered": 0, "coverage_rate": 0.0},
    }

    # Count ground truth by intent
    for gt in ground_truth_cases:
        intent = gt.get("test_intent", "connectivity")
        if intent in coverage:
            coverage[intent]["gt_count"] += 1

    # Check coverage: for each GT case, does any generated case cover the same transition?
    for gt in ground_truth_cases:
        intent = gt.get("test_intent", "connectivity")
        gt_trans = gt.get("source_transition", {})
        gt_from = gt_trans.get("from", "").lower()
        gt_to = gt_trans.get("to", "").lower()

        covered = False
        for gen in generated_cases:
            gen_text = json.dumps(gen).lower()
            # Simple heuristic: both source and target states mentioned
            if gt_from in gen_text and gt_to in gen_text:
                covered = True
                break

        if covered and intent in coverage:
            coverage[intent]["covered"] += 1

    # Compute rates
    for intent in coverage:
        gt_count = coverage[intent]["gt_count"]
        if gt_count > 0:
            coverage[intent]["coverage_rate"] = round(
                coverage[intent]["covered"] / gt_count, 4
            )

    # Overall
    total_gt = sum(c["gt_count"] for c in coverage.values())
    total_covered = sum(c["covered"] for c in coverage.values())
    overall_rate = round(total_covered / total_gt, 4) if total_gt > 0 else 0.0

    coverage["overall"] = {
        "total_gt_scenarios": total_gt,
        "total_covered": total_covered,
        "overall_coverage_rate": overall_rate,
    }

    return coverage


# ═══════════════════════════════════════════════════════════════════
# Metric 4: Human Evaluation Template (Likert-5)
# ═══════════════════════════════════════════════════════════════════

def generate_human_eval_template(generated_cases: list, sample_size: int = 20) -> list:
    """Generate a human evaluation form for Likert-5 scoring.

    Randomly samples test cases and creates a scoring template.
    """
    import random
    random.seed(42)

    sample = random.sample(generated_cases, min(sample_size, len(generated_cases)))

    eval_form = []
    for i, tc in enumerate(sample):
        eval_form.append({
            "eval_id": i + 1,
            "test_case": tc,
            "scores": {
                "executability": {"label": "可执行性 (1-5)", "score": None,
                    "description.txt": "能否直接映射至测试设备的执行步骤"},
                "precision": {"label": "精确性 (1-5)", "score": None,
                    "description.txt": "参数、条件和预期结果是否足够精确"},
                "completeness": {"label": "完整性 (1-5)", "score": None,
                    "description.txt": "前置条件、执行步骤、预期结果和清理步骤是否齐全"},
            },
            "expert_notes": "",
        })

    return eval_form


# ═══════════════════════════════════════════════════════════════════
# Main Evaluation Runner
# ═══════════════════════════════════════════════════════════════════

def evaluate_results_file(results_path: str) -> dict:
    """Run all four evaluation metrics on a results file."""
    with open(results_path, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    summary = {}

    for proto, data in all_results.items():
        print(f"\n  {proto}:")
        generated = data.get("generated_test_cases", [])
        ground_truth = data.get("ground_truth_test_cases", [])

        if not generated:
            print(f"    No generated test cases — skipping")
            continue

        hpc_result = compute_hpc(generated, proto)
        cvr_result = compute_cvr(generated, proto)
        cov_result = compute_coverage(generated, ground_truth, proto)

        print(f"    HPC={hpc_result['HPC']:.3f}  CVR={cvr_result['CVR']:.3f}  "
              f"Coverage={cov_result['overall']['overall_coverage_rate']:.3f}")

        summary[proto] = {
            "hard_parameter_consistency": hpc_result,
            "constraint_violation_rate": cvr_result,
            "coverage": cov_result,
        }

    # Compute macro-averages
    hpc_values = [s["hard_parameter_consistency"]["HPC"] for s in summary.values()]
    cvr_values = [s["constraint_violation_rate"]["CVR"] for s in summary.values()]
    cov_values = [s["coverage"]["overall"]["overall_coverage_rate"] for s in summary.values()]

    import numpy as np
    macro = {
        "macro_avg_HPC": round(np.mean(hpc_values), 4) if hpc_values else 0.0,
        "macro_avg_CVR": round(np.mean(cvr_values), 4) if cvr_values else 0.0,
        "macro_avg_coverage": round(np.mean(cov_values), 4) if cov_values else 0.0,
    }

    return {"per_protocol": summary, "macro_averages": macro}


def main():
    import sys

    if len(sys.argv) > 1:
        results_file = sys.argv[1]
    else:
        # Default
        results_file = os.path.join(RESULTS_DIR, "exp2_baseline1_e2e_llm.json")
        if not os.path.exists(results_file):
            print(f"Results file not found: {results_file}")
            print("Usage: python eval_metrics.py <results.json>")
            print("Available results files:")
            for f in os.listdir(RESULTS_DIR) if os.path.exists(RESULTS_DIR) else []:
                if f.endswith(".json"):
                    print(f"  {f}")
            return

    print(f"Evaluating: {results_file}")
    print(f"{'='*60}")

    summary = evaluate_results_file(results_file)

    out_path = results_file.replace(".json", "_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Macro-Average Results:")
    print(f"  HPC (Hard Parameter Consistency): {summary['macro_averages']['macro_avg_HPC']:.4f}")
    print(f"  CVR (Constraint Violation Rate):  {summary['macro_averages']['macro_avg_CVR']:.4f}")
    print(f"  Coverage:                          {summary['macro_averages']['macro_avg_coverage']:.4f}")
    print(f"\nMetrics saved to: {out_path}")

    # Also generate a human evaluation template
    all_generated = []
    for proto, data in json.load(open(results_file, "r", encoding="utf-8")).items():
        all_generated.extend(data.get("generated_test_cases", []))

    if all_generated:
        eval_form = generate_human_eval_template(all_generated)
        form_path = results_file.replace(".json", "_human_eval_template.json")
        with open(form_path, "w", encoding="utf-8") as f:
            json.dump(eval_form, f, indent=2, ensure_ascii=False)
        print(f"Human evaluation template saved to: {form_path}")
        print(f"  ({len(eval_form)} sampled test cases for expert Likert-5 scoring)")


if __name__ == "__main__":
    main()
