from pathlib import Path
import joblib
import pandas as pd
import yaml

from routing.complex_router import FEATURE_COLUMNS, extract_features
from model_registry import MODEL_REGISTRY

BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "classify" / "complexity_classifier.joblib"
ROUTING_PATH = BASE_DIR / "routing" / "routing.yaml"


def predict_tier(prompt: str) -> str:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Classifier not found. Run `python train_classifier.py` first."
        )
    classifier = joblib.load(MODEL_PATH)
    features = pd.DataFrame(
        [extract_features(prompt)],
        columns=FEATURE_COLUMNS,
    )
    return str(classifier.predict(features)[0])


def route_prompt(prompt: str) -> dict:
    tier = predict_tier(prompt)
    with open(ROUTING_PATH, encoding="utf-8") as f:
        routing = yaml.safe_load(f)

    # Get the primary model for the predicted tier
    tier_config = routing["routing"].get(tier, {})
    model_key = tier_config.get("primary")

    if not model_key:
        raise ValueError(
            f"No primary model configured for tier: {tier}"
        )

    if model_key not in MODEL_REGISTRY:
        raise KeyError(
            f"Routing config references unknown model key: {model_key}"
        )

    return {
        "tier": tier,
        "model_key": model_key,
        "model_config": MODEL_REGISTRY[model_key],
    }
