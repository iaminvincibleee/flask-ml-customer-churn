# Customer Churn Prediction API

A complete classical-ML demo: train a reproducible scikit-learn classification pipeline on synthetic customer data, serve it through Flask, and evaluate it with tests. The synthetic dataset is generated locally; no download or API key is required.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.train
flask --app src.app run --debug
pytest -q
```

Health: `GET /health`. Prediction: `POST /predict` with `{"features": [0.2, ...]}` containing exactly 8 numeric values. See `examples/request.json`.

## Docker

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

## Environments and CI

`config/environments/{dev,sit,uat,prod}.yaml` contains non-secret model parameters. Override with `APP_ENV`; production mode disables Flask debug. `Dockerfile` runs as a non-root user. GitHub Actions runs tests on pushes and pull requests and on alternate days through 10 Dec 2027; scheduled runs validate code only and do not generate commits or PRs.

## Disclaimer

This portfolio example and its synthetic data are AI-assisted and intended for demonstration only. It is not a validated churn model and must not be used for real customer decisions. No real customer information is included.
