import load_env  # noqa: F401 — загружает .env до импорта MLflow

import mlflow
from sklearn.tree import DecisionTreeClassifier

from config import config
from data import get_data
from tracking import log_classification_metrics, setup_mlflow


def train(model, x_train, y_train) -> None:
    model.fit(x_train, y_train)


def test(model, x_test, y_test) -> None:
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)
    log_classification_metrics(y_test, y_pred, y_proba)


def log_model_parameters(model: DecisionTreeClassifier) -> None:
    mlflow.log_param("tree/max_depth", model.get_depth())
    mlflow.log_param("tree/n_leaves", model.get_n_leaves())
    mlflow.log_param("tree/criterion", model.criterion)


if __name__ == "__main__":
    setup_mlflow()
    dt_config = config["decision_tree"]

    with mlflow.start_run(run_name="Decision Tree"):
        mlflow.log_params(dt_config)

        decision_tree_model = DecisionTreeClassifier(
            random_state=config["random_state"],
            max_depth=dt_config["max_depth"],
            criterion=dt_config["criterion"],
        )

        data = get_data()
        train(decision_tree_model, data["x_train"], data["y_train"])
        log_model_parameters(decision_tree_model)
        test(decision_tree_model, data["x_test"], data["y_test"])
        mlflow.sklearn.log_model(
            decision_tree_model,
            name="model",
            registered_model_name=config["mlflow_registry"]["decision_tree"],
            serialization_format="skops",
            input_example=data["x_test"][:1],
        )
