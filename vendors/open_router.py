import os
import requests
from typing import Any


class OpenRouterModelFilter:

    def __init__(self, api_key: str):
        self.url = "https://openrouter.ai/api/v1/models"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    def get_models(
        self,
        input_modality: str = "text",
        output_modality: str = "text",
        min_price: float = 0,
        max_price: float = 0,
    ) -> list[dict[str, Any]]:

        params = {
            "limit": 500,
            "input_modalities": input_modality,
            "output_modalities": output_modality,
            "min_price": min_price,
            "max_price": max_price,
        }

        response = requests.get(
            self.url,
            headers=self.headers,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        models = response.json().get("data", [])

        return [
            {
                "id": model.get("id"),
                "name": model.get("name"),
                "input_modalities": model.get(
                    "architecture", {}
                ).get("input_modalities", []),
                "output_modalities": model.get(
                    "architecture", {}
                ).get("output_modalities", []),
                "prompt_price": model.get(
                    "pricing", {}
                ).get("prompt"),
                "completion_price": model.get(
                    "pricing", {}
                ).get("completion"),
                "context_length": model.get("context_length"),
            }
            for model in models
            if float(model.get("pricing", {}).get("prompt", -1)) == 0
            and float(model.get("pricing", {}).get("completion", -1)) == 0
        ]
