import load_env  # noqa: F401 — загружает .env до импорта ClearML SDK

from clearml import Task
from sklearn.tree import DecisionTreeClassifier

from config import config
from data import get_data
from tracking import log_classification_metrics


def train(model, x_train, y_train) -> None:
    model.fit(x_train, y_train)


def test(task: Task, model, x_test, y_test) -> None:
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)
    log_classification_metrics(task, y_test, y_pred, y_proba)


def log_model_parameters(task: Task, model: DecisionTreeClassifier) -> None:
    task.set_parameter("tree/max_depth", model.get_depth(), value_type="int")
    task.set_parameter("tree/n_leaves", model.get_n_leaves(), value_type="int")
    task.set_parameter("tree/criterion", model.criterion)


if __name__ == "__main__":
    task = Task.init(
        project_name="Digits",
        task_name="Decision Tree",
        task_type=Task.TaskTypes.training,
    )

    dt_config = config["decision_tree"]
    task.connect(dt_config)

    decision_tree_model = DecisionTreeClassifier(
        random_state=config["random_state"],
        max_depth=dt_config["max_depth"],
        criterion=dt_config["criterion"],
    )

    data = get_data()
    train(decision_tree_model, data["x_train"], data["y_train"])
    log_model_parameters(task, decision_tree_model)
    test(task, decision_tree_model, data["x_test"], data["y_test"])

    task.close()
