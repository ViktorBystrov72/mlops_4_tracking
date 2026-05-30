from clearml import Task
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def log_classification_metrics(
    task: Task,
    y_test,
    y_pred,
    y_proba,
) -> None:
    logger = task.get_logger()

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    auc = roc_auc_score(y_test, y_proba, multi_class="ovr")

    logger.report_single_value("accuracy", accuracy)
    logger.report_single_value("f1", f1)
    logger.report_single_value("auc_roc", auc)

    logger.report_scalar("metrics", "accuracy", iteration=0, value=accuracy)
    logger.report_scalar("metrics", "f1", iteration=0, value=f1)
    logger.report_scalar("metrics", "auc_roc", iteration=0, value=auc)

    cm = confusion_matrix(y_test, y_pred)
    logger.report_confusion_matrix(
        "confusion_matrix",
        "test",
        iteration=0,
        matrix=cm,
        xaxis="Predicted",
        yaxis="Actual",
        yaxis_reversed=True,
    )

    print(f"accuracy={accuracy:.4f}, f1={f1:.4f}, auc_roc={auc:.4f}")
