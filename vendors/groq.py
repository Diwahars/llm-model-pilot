import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

def fetch_groq_models():
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.models.list()
    excluded_keywords = [
        "prompt-guard",
        "safeguard",
        "classification",
        "classifier"
    ]

    return [
        {
            "provider": "groq",
            "id": model.id,
            "name": getattr(model, "name", model.id),
            "owned_by": model.owned_by,
            "context_window": getattr(model, "context_window", None),
            "max_completion_tokens": getattr(
                model, "max_completion_tokens", None
            ),
            "input_modalities": model.input_modalities,
            "output_modalities": model.output_modalities,
        }
        for model in response.data
        if getattr(model, "active", False)
        and model.input_modalities == ["text"]
        and model.output_modalities == ["text"]
        and not any(keyword in model.id for keyword in excluded_keywords)
    ]
