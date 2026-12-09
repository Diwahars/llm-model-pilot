"""Train/evaluate the complexity classifier using reviewed feedback only."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from routing.complex_router import FEATURE_COLUMNS, extract_features

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
BASE_DATA = ROOT / "labeled_prompts.csv"
FAILURE_DATA = PROJECT_ROOT / "data" / "routing_failures.csv"
MODEL_PATH = ROOT / "complexity_classifier.joblib"

def main():
    if not BASE_DATA.exists():
        raise FileNotFoundError(BASE_DATA)
    frames = [pd.read_csv(BASE_DATA)]
    if FAILURE_DATA.exists():
        feedback = pd.read_csv(FAILURE_DATA)
        if {"prompt", "human_reviewed", "corrected_tier"}.issubset(feedback.columns):
            reviewed = feedback[
                feedback["human_reviewed"].astype(str).str.lower().isin(["true", "1", "yes"])
                & feedback["corrected_tier"].notna()
                & (feedback["corrected_tier"].astype(str).str.strip() != "")
            ]
            if not reviewed.empty:
                frames.append(pd.DataFrame({
                    "prompt": reviewed["prompt"],
                    "tier": reviewed["corrected_tier"],
                }))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["prompt", "tier"])
    df = df.drop_duplicates(subset=["prompt"], keep="last")
    X = pd.DataFrame(df["prompt"].astype(str).apply(extract_features).tolist(), columns=FEATURE_COLUMNS)
    y = df["tier"].astype(str)
    if y.nunique() < 2:
        raise RuntimeError("Need at least two complexity tiers to train.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=2,
        class_weight="balanced", random_state=42,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Training examples: {len(df)}")
    print(f"Held-out accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, zero_division=0))
    candidate = MODEL_PATH.with_suffix(".candidate.joblib")
    joblib.dump(model, candidate)
    # Promote only after a successful train/evaluation run; retain prior model backup.
    if MODEL_PATH.exists():
        backup = MODEL_PATH.with_suffix(".previous.joblib")
        backup.write_bytes(MODEL_PATH.read_bytes())
    candidate.replace(MODEL_PATH)
    print(f"Saved classifier: {MODEL_PATH}")

if __name__ == "__main__":
    main()
