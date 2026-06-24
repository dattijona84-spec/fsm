"""
Experiment 1: Knowledge Graph Construction — Shared Configuration
Evaluates extraction of protocol state machines (states + transitions) from RFC specs.
"""

import os
import json

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "..", "datasets", "psmbench")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "..", "results", "exp1")
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Protocols in PSMBench ---
PROTOCOLS = [
    "TCP", "BGP", "DCCP", "DHCP", "FTP", "IMAP", "MQTT",
    "NNTP", "POP3", "PPP", "PPTP", "RTSP", "SIP", "SMTP",
]

# --- Domain Ontology (Section 3.4) ---
NODE_TYPES = [
    "Protocol", "State", "Timer", "Transition",
    "Message", "Parameter", "Constraint", "Entity", "Requirement",
]

RELATION_TYPES = [
    "OUTGOING",        # State → Transition
    "TO_STATE",        # Transition → State
    "TRIGGERS",        # Message → Transition
    "GENERATES_ACTION",# Transition → Message
    "GUARDS",          # Constraint → Transition
    "CONTAINS",        # Message → Parameter
    "SENDS",           # Entity → Message
    "RECEIVES",        # Entity → Message
    "SPECIFIES",       # Requirement → Element
]

# --- LLM API Configuration ---
# Load from .env file (project root), falling back to environment variables.
def _load_env():
    """Load API config from .env file at project root."""
    env_path = os.path.join(BASE_DIR, "..", "..", "..", ".env")
    env = {}
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                env[key.strip()] = val.strip()
    return env

_env = _load_env()
LLM_API_KEY = _env.get("API_KEY") or os.environ.get("OPENAI_API_KEY", "")
LLM_BASE_URL = _env.get("BASE_URL") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = _env.get("MODEL_NAME") or os.environ.get("LLM_MODEL", "gpt-4o")
FAST_MODEL = _env.get("FAST_MODEL") or "deepseek-chat"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 16384

# Model routing thresholds
PROMPT_LENGTH_THRESHOLD = 50000  # chars: above this, use pro for reasoning
FAST_MAX_TOKENS = 4096           # token budget for fast/flash model

def route_model(prompt: str, task_type: str = "extraction") -> tuple:
    """Auto-select model and token budget based on task complexity.

    Rules:
    - Long prompt (>50K chars) AND complex task → pro model with large budget
    - Short prompt OR simple task → fast model with small budget
    - "generation" or "reasoning" tasks always use pro

    Returns (model_name, max_tokens).
    """
    is_long = len(prompt) > PROMPT_LENGTH_THRESHOLD
    is_complex = task_type in ("generation", "reasoning", "test_case")

    if is_complex or is_long:
        return LLM_MODEL, LLM_MAX_TOKENS
    else:
        return FAST_MODEL, FAST_MAX_TOKENS

# --- PSMBench Evaluation Thresholds ---
STATE_SIM_THRESHOLD = 0.5
TRANSITION_SIM_THRESHOLD = 0.5

# --- Output Schema (PSMBench-compatible) ---
OUTPUT_SCHEMA = {
    "states": ["<list of state names>"],
    "initial_state": "<initial state name>",
    "final_states": ["<list of final state names>"],
    "transitions": [
        {
            "from": "<source state>",
            "event": "<triggering event>",
            "action": "<resulting action>",
            "to": "<target state>"
        }
    ]
}


def load_protocol_data(protocol: str) -> dict:
    """Load segments and ground truth for a protocol."""
    proto_dir = os.path.join(DATA_DIR, protocol)

    # Find the segments file
    seg_files = [f for f in os.listdir(proto_dir) if f.endswith("_segments.json")]
    if not seg_files:
        raise FileNotFoundError(f"No segments file for {protocol}")
    with open(os.path.join(proto_dir, seg_files[0]), "r", encoding="utf-8") as f:
        segments = json.load(f)

    # Find the ground truth state machine
    sm_files = [f for f in os.listdir(proto_dir) if f.endswith("_state_machine.json")]
    if not sm_files:
        raise FileNotFoundError(f"No state machine file for {protocol}")
    with open(os.path.join(proto_dir, sm_files[0]), "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    return {"segments": segments, "ground_truth": ground_truth}


def load_all_protocols():
    """Load data for all protocols. Returns dict[protocol_name] = {segments, ground_truth}."""
    data = {}
    for proto in PROTOCOLS:
        try:
            data[proto] = load_protocol_data(proto)
        except FileNotFoundError as e:
            print(f"Warning: skipping {proto}: {e}")
    return data


def call_llm(prompt: str, system_prompt: str = None, task_type: str = "extraction") -> str:
    """Call the LLM API with automatic pro/flash model routing.

    Args:
        prompt: The user prompt text.
        system_prompt: Optional system prompt.
        task_type: One of "extraction" (simple JSON), "generation" (test cases),
                   "reasoning" (complex logic). Determines model selection.

    Returns:
        The model's content response text.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Install openai: pip install openai")

    model, max_tok = route_model(prompt, task_type)

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=LLM_TEMPERATURE,
        max_tokens=max_tok,
        timeout=120,  # 2-minute timeout per API call
    )
    return response.choices[0].message.content
