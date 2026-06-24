"""Quick API test to verify model name works."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp1_kg"))

env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env")
env = {}
with open(env_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        env[key.strip()] = val.strip()

print(f"MODEL_NAME: {env.get('MODEL_NAME')}")

from openai import OpenAI
client = OpenAI(api_key=env["API_KEY"], base_url=env["BASE_URL"])
try:
    r = client.chat.completions.create(
        model=env["MODEL_NAME"],
        messages=[{"role": "user", "content": 'Output ONLY valid JSON: {"answer": "hello"}'}],
        max_tokens=100,
    )
    choice = r.choices[0]
    msg = choice.message
    print(f"content: {repr(msg.content)}")
    print(f"reasoning_content: {repr(getattr(msg, 'reasoning_content', 'N/A'))}")
    print(f"finish_reason: {choice.finish_reason}")
    print(f"model: {r.model}")
except Exception as e:
    print(f"ERROR: {e}")
