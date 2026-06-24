"""
Experiment 2: Test Case Generation — Shared Configuration (Section 4.3)

Generates natural-language test cases from protocol knowledge graphs (state machines).
Evaluates hard parameter consistency, constraint violation rate, and coverage.
"""

import os
import json

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "..", "datasets", "psmbench")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "..", "results", "exp2")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Import experiment 1 config for KG data access
import sys
sys.path.insert(0, os.path.join(BASE_DIR, "..", "exp1_kg"))
from config import (
    PROTOCOLS, load_protocol_data, call_llm,
    LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
)

# --- Test Intent Categories (Section 3.6) ---
TEST_INTENTS = {
    "connectivity": "正向协议连通性 — path coverage through valid transitions",
    "boundary": "逆向边界与容错 — boundary values, illegal triggers, error handling",
    "timing": "时序中断与保活 — timer timeouts, keep-alive mechanisms, retry limits",
}

# --- Protocol Hard Constraints (examples, extend per protocol) ---
# These are used by the rule engine for constraint violation checking.
PROTOCOL_CONSTRAINTS = {
    "TCP": [
        "必须先建立连接(三次握手)才能传输数据",
        "FIN_WAIT-2状态必须在收到对端FIN后才能进入TIME-WAIT",
        "TIME-WAIT状态必须等待2MSL超时后才能回到CLOSED",
        "SYN_SENT状态收到SYN+ACK后必须回复ACK进入ESTABLISHED",
    ],
    "BGP": [
        "BGP speaker必须先建立TCP连接才能交换UPDATE消息",
        "收到NOTIFICATION消息后必须关闭连接回到IDLE",
    ],
    # Add more protocols as needed
}

# --- Test Case Output Schema ---
TEST_CASE_SCHEMA = {
    "test_id": "TC-<PROTOCOL>-<INTENT>-<NNN>",
    "test_intent": "connectivity | boundary | timing",
    "preconditions": ["list of prerequisite states/conditions"],
    "test_steps": [
        {
            "step": 1,
            "action": "what the tester does/sends",
            "expected_reaction": "what the DUT should do in response",
        }
    ],
    "expected_result": "final expected state/condition",
    "cleanup_steps": ["steps to restore initial state"],
}


def load_kg_from_state_machine(protocol: str) -> dict:
    """Load the protocol state machine as a knowledge graph structure.

    Converts PSMBench ground truth to KG nodes and edges:
    - States → nodes of type 'State'
    - Transitions → edges with event/action labels
    """
    data = load_protocol_data(protocol)
    sm = data["ground_truth"]

    nodes = []
    edges = []

    # State nodes
    for s in sm.get("states", []):
        is_initial = s == sm.get("initial_state", "")
        is_final = s in sm.get("final_states", [])
        nodes.append({
            "id": s,
            "type": "State",
            "properties": {
                "is_initial": is_initial,
                "is_final": is_final,
            }
        })

    # Transition edges
    for i, t in enumerate(sm.get("transitions", [])):
        edge_id = f"T{i}"
        edges.append({
            "id": edge_id,
            "type": "Transition",
            "from": t.get("from", ""),
            "to": t.get("to", ""),
            "properties": {
                "event": t.get("event", ""),
                "action": t.get("action", ""),
            }
        })

    return {
        "protocol": protocol,
        "nodes": nodes,
        "edges": edges,
        "rfc_sections": [s.get("tag", "") for s in data.get("segments", [])],
    }


def derive_ground_truth_test_cases(protocol: str) -> list:
    """Derive reference test cases from the ground truth state machine.

    Each transition becomes one connectivity test case.
    Timer-related states produce timing test cases.
    Error/reset transitions produce boundary test cases.
    """
    data = load_protocol_data(protocol)
    sm = data["ground_truth"]
    test_cases = []
    tc_id = 0

    for i, t in enumerate(sm.get("transitions", [])):
        tc_id += 1
        from_s = t.get("from", "")
        to_s = t.get("to", "")
        event = t.get("event", "")
        action = t.get("action", "")

        # Classify intent
        if any(kw in event.lower() for kw in ["timeout", "timer", "msl", "retry"]):
            intent = "timing"
        elif any(kw in event.lower() for kw in ["rst", "reset", "error", "close", "delete"]):
            intent = "boundary"
        else:
            intent = "connectivity"

        tc = {
            "test_id": f"TC-{protocol}-{intent.upper()}-{tc_id:03d}",
            "test_intent": intent,
            "source_transition": {
                "from": from_s,
                "event": event,
                "action": action,
                "to": to_s,
            },
            "preconditions": [f"DUT is in {from_s} state"],
            "test_steps": [
                {
                    "step": 1,
                    "action": f"Trigger event: {event}",
                    "expected_reaction": f"DUT performs: {action}" if action else "DUT transitions accordingly",
                }
            ],
            "expected_result": f"DUT enters {to_s} state",
            "cleanup_steps": ["Reset DUT to initial state"],
        }
        test_cases.append(tc)

    return test_cases
