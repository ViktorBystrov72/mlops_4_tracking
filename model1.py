import load_env  # noqa: F401 — загружает .env до импорта ClearML SDK

from clearml import Task
from sklearn.linear_model import LogisticRegression

from config import config
from data import get_data
from tracking import log_classification_metrics


def train(model, x_train, y_train) -> None:
    model.fit(x_train, y_train)


def test(task: Task, model, x_test, y_test) -> None:
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)
    log_classification_metrics(task, y_test, y_pred, y_proba)


def log_model_parameters(task: Task, model: LogisticRegression) -> None:
    task.set_parameter("regularization/C", model.C, value_type="float")
    task.set_parameter("regularization/penalty", model.penalty)
    task.set_parameter("regularization/solver", model.solver)
    task.set_parameter("regularization/max_iter", model.max_iter, value_type="int")

    task.get_logger().report_histogram(
        "coefficients",
        "coef_values",
        values=model.coef_.flatten(),
        iteration=0,
    )
    task.get_logger().report_histogram(
        "coefficients",
        "intercept_values",
        values=model.intercept_.flatten(),
        iteration=0,
    )


if __name__ == "__main__":
    task = Task.init(
        project_name="Digits",
        task_name="Logistic Regression",
        task_type=Task.TaskTypes.training,
    )

    lr_config = config["logistic_regression"]
    task.connect(lr_config)

    logistic_regression_model = LogisticRegression(
        C=lr_config["C"],
        penalty=lr_config["penalty"],
        solver=lr_config["solver"],
        max_iter=lr_config["max_iter"],
        random_state=config["random_state"],
    )

    data = get_data()
    train(logistic_regression_model, data["x_train"], data["y_train"])
    log_model_parameters(task, logistic_regression_model)
    test(task, logistic_regression_model, data["x_test"], data["y_test"])

    task.close()
