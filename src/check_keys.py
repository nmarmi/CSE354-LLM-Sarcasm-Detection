"""Check which API keys in .env work, and list the models each one can use.
Never prints the keys themselves.

  python src/check_keys.py            # check keys + list models
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import llm_clients  # noqa: E402  (loads .env)


def check(name, env, list_models):
    if not os.environ.get(env, "").strip():
        if name == "anthropic":
            # the SDK can also use an `ant auth login` profile
            pass
        else:
            print(f"[{name}] {env} is empty in .env - skipped\n")
            return
    try:
        models = list_models()
        print(f"[{name}] OK - {len(models)} models available, e.g.:")
        for m in models[:40]:
            print("   ", m)
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] FAILED: {type(e).__name__}: {str(e)[:300]}")
    print()


check("anthropic", "ANTHROPIC_API_KEY",
      lambda: [m.id for m in llm_clients._anthropic().models.list()])
check("gemini", "GEMINI_API_KEY",
      lambda: [m.name.removeprefix("models/") for m in llm_clients._gemini().models.list()
               if "generateContent" in (m.supported_actions or [])])
check("groq", "GROQ_API_KEY",
      lambda: sorted(m.id for m in llm_clients._groq().models.list().data))
