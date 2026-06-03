# Вы можете свободно менять параметры моделей и добавлять новые
config = {
    "random_state": 42,
    "data": {
        "test_size": 0.2,
    },
    "logistic_regression": {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": 200,
    },
    "decision_tree": {
        "max_depth": 10,
        "criterion": "gini",
    },
    "mlflow_registry": {
        "logistic_regression": "digits-logistic-regression",
        "decision_tree": "digits-decision-tree",
    },
}
