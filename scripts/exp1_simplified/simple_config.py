"""
Simplified experiment: behavioral core extraction only.
Imports shared config from exp1_kg, overrides ontology to State+Transition only.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp1_kg"))
from config import *  # Inherit: PROTOCOLS, load_protocol_data, call_llm, RESULTS_DIR, DATA_DIR

# Override: simplified ontology for behavioral core
SIMPLIFIED_NODE_TYPES = {
    "State": {
        "name": "Exact state name from RFC text",
        "description": "Brief description",
        "is_initial": "True if starting state",
        "is_final": "True if terminal state",
    },
    "Transition": {
        "name": "Short name for the transition",
        "description": "What triggers it and what happens",
    },
}

SIMPLIFIED_RELATION_TYPES = [
    {"name": "OUTGOING", "domain": "State", "range": "Transition",
     "description": "The state from which this transition originates"},
    {"name": "TO_STATE", "domain": "Transition", "range": "State",
     "description": "The state reached after this transition"},
]

SIMPLIFIED_SYSTEM_PROMPT = """You are a network protocol analyst. Extract the protocol state machine from the given RFC section.

=== ALLOWED NODE TYPES (ONLY THESE) ===

State:
  - name: exact state name from the RFC text (1-3 words)
  - description: brief description of what happens in this state
  - is_initial: true if this is the starting state of the protocol
  - is_final: true if this is a terminal/ending state

Transition:
  - name: short name for this transition (e.g. "receive SYN")
  - description: what triggers this transition and what actions occur

=== ALLOWED RELATION TYPES (ONLY THESE) ===

OUTGOING: State → Transition
  Connects a state to a transition that can occur from that state.
  Every transition MUST have exactly one OUTGOING from a state.

TO_STATE: Transition → State
  Connects a transition to the state it leads to.
  Every transition MUST have exactly one TO_STATE to a state.

=== EXTRACTION RULES ===

1. ONLY use the State and Transition types listed above. Do NOT create any other node types.
2. ONLY use the OUTGOING and TO_STATE relations. Do NOT create any other relation types.
3. Every Transition MUST have BOTH an OUTGOING and a TO_STATE relation.
4. Use exact state names as they appear in the RFC text.
5. Extract 3-20 nodes total.
6. Every node and relation must be explicitly supported by the section text.

Output a JSON object with "nodes" and "relations" arrays."""

# Keywords for section filtering (simplified — focus on state machine content)
SIMPLIFIED_STATE_KW = {
    "state", "transition", "machine", "fsm", "finite state",
    "connect", "establish", "close", "handshake",
    "listen", "open", "active", "passive", "send", "receive",
}
