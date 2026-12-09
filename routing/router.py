from pathlib import Path
import joblib
import pandas as pd
import yaml
from routing.complex_router import FEATURE_COLUMNS, extract_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "classify" / "complexity_classifier.joblib"
ROUTING_PATH = BASE_DIR / "routing" / "routing.yaml"

def predict_tier(prompt: str) -> str:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Classifier not found. Run `python classify/classifier.py` first.")
    classifier = joblib.load(MODEL_PATH)
    features = pd.DataFrame([extract_features(prompt)], columns=FEATURE_COLUMNS)
    return str(classifier.predict(features)[0])

def route_prompt(prompt: str, model_registry: dict | None = None) -> dict:
    tier = predict_tier(prompt)
    with ROUTING_PATH.open(encoding="utf-8") as f:
        routing = yaml.safe_load(f) or {}
    tier_config = routing.get("routing", {}).get(tier, {})
    model_key = tier_config.get("primary")
    if not model_key:
        raise ValueError(f"No primary model configured for tier: {tier}")
    if model_registry is not None:
        if model_key not in model_registry:
            raise KeyError(f"Routing config references unknown model key: {model_key}")
        config = model_registry[model_key]
    else:
        # Backward-compatible import only when caller has not supplied a registry.
        from model_registry import MODEL_REGISTRY
        if model_key not in MODEL_REGISTRY:
            raise KeyError(f"Routing config references unknown model key: {model_key}")
        config = MODEL_REGISTRY[model_key]
    return {"tier": tier, "model_key": model_key, "model_config": config}
