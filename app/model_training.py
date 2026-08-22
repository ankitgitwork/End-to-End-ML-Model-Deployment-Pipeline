"""
Trains a customer churn-risk classifier on synthetic data and registers
it via ModelRegistry. Standing in for a real labeled dataset — the
value here is the reproducible train -> evaluate -> version -> serve
pipeline, not this particular dataset.

Usage:
    python -m app.model_training
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from app.model_registry import ModelRegistry

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "contract_length_months",
]


def generate_synthetic_churn_data(n_samples: int = 4000, seed: int = 42):
    rng = np.random.RandomState(seed)

    tenure_months = rng.randint(1, 72, n_samples)
    monthly_charges = rng.uniform(15, 150, n_samples)
    total_charges = tenure_months * monthly_charges * rng.uniform(0.9, 1.1, n_samples)
    num_support_tickets = rng.poisson(1.5, n_samples)
    contract_length_months = rng.choice([1, 12, 24], n_samples)

    X = np.column_stack([
        tenure_months, monthly_charges, total_charges,
        num_support_tickets, contract_length_months,
    ])

    # Synthetic churn signal: short tenure, high charges, many tickets,
    # short contracts push churn probability up
    churn_score = (
        -0.04 * tenure_months
        + 0.02 * monthly_charges
        + 0.6 * num_support_tickets
        - 0.05 * contract_length_months
        + rng.normal(0, 1.5, n_samples)
    )
    y = (churn_score > np.percentile(churn_score, 70)).astype(int)

    return X, y


def train_and_register():
    X, y = generate_synthetic_churn_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "test_size": len(y_test),
    }

    registry = ModelRegistry()
    meta = registry.save(
        model, feature_names=FEATURE_NAMES,
        model_type="RandomForestClassifier", metrics=metrics,
    )

    print(f"Trained and registered model {meta.version}")
    print(f"Metrics: {metrics}")
    return meta


if __name__ == "__main__":
    train_and_register()
