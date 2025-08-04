import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)


def get_metrics(y_true, y_pred, target_labels):
    print("Confusion matrix:")
    cm = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(cm, index=target_labels, columns=target_labels)
    print(df_cm.to_string())

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=target_labels))

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Macro F1-score:", f1_score(y_true, y_pred, average="macro"))
