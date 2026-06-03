import argparse

import load_env  # noqa: F401
import mlflow
from sklearn.datasets import load_digits

from config import config
from tracking import setup_mlflow

REGISTRY_NAMES = config["mlflow_registry"]


def predict(model_name: str, version: str = "production") -> None:
    setup_mlflow()
    if version.isdigit() or version == "latest":
        model_uri = f"models:/{model_name}/{version}"
    else:
        model_uri = f"models:/{model_name}@{version}"
    model = mlflow.pyfunc.load_model(model_uri)

    sample = load_digits().data[:1]
    prediction = model.predict(sample)

    print(f"Model URI: {model_uri}")
    print(f"Sample shape: {sample.shape}")
    print(f"Prediction: {prediction}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inference: загрузка модели из Registry и предсказание на примере",
    )
    parser.add_argument(
        "model",
        choices=["lr", "dt"],
        help="lr — logistic regression, dt — decision tree",
    )
    parser.add_argument(
        "--version",
        default="production",
        help="номер версии, 'latest' или alias (default: production)",
    )
    args = parser.parse_args()

    registry_name = (
        REGISTRY_NAMES["logistic_regression"]
        if args.model == "lr"
        else REGISTRY_NAMES["decision_tree"]
    )
    predict(registry_name, args.version)
