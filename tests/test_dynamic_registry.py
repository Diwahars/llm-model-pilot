"""Manual provider-discovery diagnostic; not an automatic unit test.

Run with `python tests/test_dynamic_registry.py` when provider credentials and
an Ollama endpoint are available. It deliberately does not run during pytest
collection because discovery performs live network calls.
"""
import os
from dotenv import load_dotenv

def main():
    load_dotenv()
    os.environ["USE_DYNAMIC_REGISTRY"] = "true"
    from model_registry import build_dynamic_registry
    print("Building dynamic model registry from provider APIs...\\n")
    registry = build_dynamic_registry()
    print(f"Total models found: {len(registry)}\\n")
    by_provider = {}
    for key, config in registry.items():
        by_provider.setdefault(config.provider_name, []).append((key, config.model_id))
    for provider, models in sorted(by_provider.items()):
        print(f"\\n{provider.upper()} ({len(models)} models):")
        for key, model_id in models:
            print(f"  {key:50s} -> {model_id}")

if __name__ == "__main__":
    main()
