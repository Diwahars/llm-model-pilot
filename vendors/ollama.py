import os
import requests
from dotenv import load_dotenv

load_dotenv()


def fetch_ollama_models(
    mode="local",
    api_key=None,
    host="http://localhost:11434",
    timeout=30
):
    """
    Fetch Ollama local or cloud models and normalize the response.

    mode: local | cloud
    """

    print(f"Fetching Ollama {mode} models...")
    print("=" * 50)
    if mode == "local":
        base_url = f"{host.rstrip('/')}/api"
        headers = {}

    elif mode == "cloud":
        base_url = "https://ollama.com/api"
        api_key = api_key or os.getenv("OLLAMA_API_KEY")

        if not api_key:
            raise ValueError("OLLAMA_API_KEY is required for cloud")

        headers = {
            "Authorization": f"Bearer {api_key}"
        }

    else:
        raise ValueError("mode must be 'local' or 'cloud'")

    session = requests.Session()
    session.headers.update(headers)

    # 1. Fetch model list
    response = session.get(
        f"{base_url}/tags",
        timeout=timeout
    )
    response.raise_for_status()

    models = response.json().get("models", [])

    normalized_models = []

    # 2. Fetch individual model capabilities
    for model in models:
        model_id = model.get("name") or model.get("model")

        if not model_id:
            continue

        try:
            details_response = session.post(
                f"{base_url}/show",
                json={"model": model_id},
                timeout=timeout
            )
            details_response.raise_for_status()

            details = details_response.json()
            capabilities = details.get("capabilities", [])

            # 3. Normalize model information
            if "completion" in capabilities:
                normalized_models.append({
                    "provider": "ollama",
                    "deployment": mode,
                    "model_id": model_id,
                    "name": model_id,
                    "capabilities": capabilities,
                    "family": model.get("details", {}).get("family"),
                    "parameter_size": model.get(
                        "details", {}
                    ).get("parameter_size"),
                    "context_length": details.get(
                        "model_info", {}
                    ).get("llama.context_length")
                })

        except requests.RequestException as exc:
            print(f"Skipping {model_id}: {exc}")

    session.close()
    print("=" * 50)
    print(f"Normalized {len(normalized_models)} models")
    print(normalized_models)
    print("=" * 50)
    return normalized_models

'''
if __name__ == "__main__":

    # Local models
    local_models = fetch_ollama_models(mode="local")

    # Cloud models
    cloud_models = fetch_ollama_models(mode="cloud")

    # Select chat-capable models
    chat_models = [
        model
        for model in local_models + cloud_models
        if "completion" in model["capabilities"]
    ]

    print(f"\nTotal local models: {len(local_models)}")
    print(f"Total cloud models: {len(cloud_models)}")
    print(f"Total chat models: {len(chat_models)}")

    for model in chat_models:
        print(
            model["deployment"],
            model["model_id"],
            model["capabilities"]
        )
'''