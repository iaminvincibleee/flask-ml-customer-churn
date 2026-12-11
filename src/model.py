"""Synthetic-data churn classifier for an educational Flask API."""

from pathlib import Path

import joblib
import yaml
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURE_COUNT = 8


def train_model(environment: str = "dev", output_path: Path | None = None):
    with (ROOT / "config" / "environments" / f"{environment}.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    x, y = make_classification(
        n_samples=config["samples"],
        n_features=FEATURE_COUNT,
        n_informative=5,
        n_redundant=1,
        weights=[0.7, 0.3],
        random_state=config["random_seed"],
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config["test_size"], random_state=config["random_seed"], stratify=y
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    metrics = {
        "accuracy": float(accuracy_score(y_test, model.predict(x_test))),
        "roc_auc": float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])),
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output_path)
    return model, metrics
