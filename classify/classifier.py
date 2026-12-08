"""Weekly classifier retraining using baseline labels plus verifier failures."""
import sys
from pathlib import Path

# Add parent directory to path to import complex_router
sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

from routing.complex_router import FEATURE_COLUMNS, extract_features

ROOT = Path(__file__).parent
BASE_DATA = ROOT / "labeled_prompts.csv"
FAILURE_DATA = ROOT / "routing_failures.csv"
MODEL_PATH = ROOT / "complexity_classifier.joblib"


def main():
    frames = [pd.read_csv(BASE_DATA)]
    if FAILURE_DATA.exists():
        failures = pd.read_csv(FAILURE_DATA)
        if not failures.empty and {"prompt", "tier"}.issubset(failures.columns):
            frames.append(failures[["prompt", "tier"]])

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["prompt", "tier"])
    df = df.drop_duplicates(subset=["prompt"], keep="last")

    X = pd.DataFrame(
        df["prompt"].astype(str).apply(extract_features).tolist(),
        columns=FEATURE_COLUMNS,
    )
    y = df["tier"].astype(str)

    if y.nunique() < 2:
        raise RuntimeError("Need at least two complexity tiers to train.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"Training examples: {len(df)}")
    print(f"Held-out accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, zero_division=0))

    joblib.dump(model, MODEL_PATH)
    print(f"Saved updated classifier: {MODEL_PATH}")


if __name__ == "__main__":
    main()
