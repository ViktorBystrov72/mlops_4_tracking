import load_env  # noqa: F401 — загружает .env до импорта MLflow

import matplotlib.pyplot as plt
import mlflow
from sklearn.linear_model import LogisticRegression

from config import config
from data import get_data
from tracking import log_classification_metrics, setup_mlflow


def train(model, x_train, y_train) -> None:
    model.fit(x_train, y_train)


def test(model, x_test, y_test) -> None:
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)
    log_classification_metrics(y_test, y_pred, y_proba)


def log_model_parameters(model: LogisticRegression) -> None:
    mlflow.log_param("regularization/C", model.C)
    mlflow.log_param("regularization/penalty", model.penalty)
    mlflow.log_param("regularization/solver", model.solver)
    mlflow.log_param("regularization/max_iter", model.max_iter)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(model.coef_.flatten(), bins=50)
    ax.set_title("Coefficients")
    ax.set_xlabel("value")
    ax.set_ylabel("count")
    fig.tight_layout()
    mlflow.log_figure(fig, "coefficients_histogram.png")
    plt.close(fig)

    mlflow.log_dict(
        {
            "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
        },
        "coefficients.json",
    )


if __name__ == "__main__":
    setup_mlflow()
    lr_config = config["logistic_regression"]

    with mlflow.start_run(run_name="Logistic Regression"):
        mlflow.log_params(lr_config)

        logistic_regression_model = LogisticRegression(
            C=lr_config["C"],
            penalty=lr_config["penalty"],
            solver=lr_config["solver"],
            max_iter=lr_config["max_iter"],
            random_state=config["random_state"],
        )

        data = get_data()
        train(logistic_regression_model, data["x_train"], data["y_train"])
        log_model_parameters(logistic_regression_model)
        test(logistic_regression_model, data["x_test"], data["y_test"])
        mlflow.sklearn.log_model(
            logistic_regression_model,
            name="model",
            registered_model_name=config["mlflow_registry"]["logistic_regression"],
            serialization_format="skops",
            input_example=data["x_test"][:1],
        )
