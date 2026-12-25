from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import AudioValidationError, extract_features

PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_PATH = PROJECT_DIR / "model.joblib"

# RAVDESS 3rd code -> binary stress label
STRESS_EMOTION_CODES = {
    "01": ("neutral", 0),
    "02": ("calm", 0),
    "03": ("happy", 0),
    "05": ("angry", 1),
    "06": ("fearful", 1),
}


def build_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[Path]]:
    """Load target emotion WAVs and extract features grouped by actor."""
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    groups: list[int] = []
    paths: list[Path] = []
    skipped = 0

    for wav_path in sorted(dataset_dir.rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            continue

        emotion_code = parts[2]
        if emotion_code not in STRESS_EMOTION_CODES:
            continue

        _, label = STRESS_EMOTION_CODES[emotion_code]
        actor_id = int(parts[-1])

        try:
            feats = extract_features(wav_path)
        except AudioValidationError as err:
            skipped += 1
            print(f"Skipping {wav_path.name}: {err}")
            continue

        rows.append(feats)
        labels.append(label)
        groups.append(actor_id)
        paths.append(wav_path)

    if not rows:
        raise RuntimeError(f"No valid target .wav files found in {dataset_dir}")

    if skipped:
        print(f"Skipped {skipped} invalid/silent files.")

    X = pd.DataFrame(rows)
    y = np.array(labels, dtype=int)
    actor_groups = np.array(groups, dtype=int)
    return X, y, actor_groups, paths


def main() -> None:
    print(f"Scanning WAV files in: {DATASET_DIR}")
    X, y, actor_groups, _ = build_dataset(DATASET_DIR)

    n_not_stressed = int(np.sum(y == 0))
    n_stressed = int(np.sum(y == 1))
    n_actors = len(np.unique(actor_groups))
    print(
        f"Loaded {len(X)} clips across {n_actors} actors "
        f"(Not Stressed: {n_not_stressed}, Stressed: {n_stressed})."
    )

    models = {
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=2.0,
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = StratifiedGroupKFold(n_splits=6)
    cv_summary: dict[str, dict[str, float]] = {}

    print("\nRunning 6-fold cross-validation grouped by actor...")
    for name, estimator in models.items():
        scores = cross_validate(
            estimator,
            X,
            y,
            groups=actor_groups,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1": "f1"},
            n_jobs=1,
        )
        acc_mean = float(np.mean(scores["test_accuracy"]))
        acc_std = float(np.std(scores["test_accuracy"]))
        f1_mean = float(np.mean(scores["test_f1"]))
        f1_std = float(np.std(scores["test_f1"]))
        cv_summary[name] = {
            "accuracy_mean": acc_mean,
            "accuracy_std": acc_std,
            "f1_mean": f1_mean,
            "f1_std": f1_std,
        }
        print(
            f"- {name:14s} | Accuracy: {acc_mean * 100:.2f}% (+/- {acc_std * 100:.2f}%) "
            f"| F1: {f1_mean * 100:.2f}% (+/- {f1_std * 100:.2f}%)"
        )

    best_name = max(
        cv_summary,
        key=lambda k: (cv_summary[k]["accuracy_mean"], cv_summary[k]["f1_mean"]),
    )
    best_model = models[best_name]
    print(f"\nBest model: {best_name}. Fitting on all {len(X)} samples...")
    best_model.fit(X, y)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": list(X.columns),
        "class_labels": {0: "Not Stressed", 1: "Stressed"},
        "cv_results": cv_summary,
        "n_samples": len(X),
        "n_actors": n_actors,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
