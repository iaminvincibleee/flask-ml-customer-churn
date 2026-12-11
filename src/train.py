"""Train the demo model and print holdout metrics."""

import json
from pathlib import Path

from .model import train_model


if __name__ == "__main__":
    _, metrics = train_model(output_path=Path("artifacts/churn-model.joblib"))
    print(json.dumps(metrics, indent=2))
