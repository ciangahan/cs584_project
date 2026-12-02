"""
eval.py

Calculates and displays metrics for one or more models performing the same task
Tasks are ["sentiment", "topic", "price_movement"] and each has unique metrics

========================================================================================================================
Example usage:

sentiment_cost_matrix = np.array([
    [0, 1, 5], 
    [1, 0, 1], 
    [5, 1, 0]
])

model1_prob = model1.predict(x_test)
model1_metrics = evaluate_model("model1", y_test, model1_prob, "sentiment", sentiment_cost_matrix)

compare_models([model1_metrics, model2_metrics, ...])

"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)

# What a better score for each metric would be - higher/lower value
METRIC_GOALS = {
    "loss":             "Low",
    "cost":             "Low",
    "accuracy":         "High",
    "top_k_accuracy":   "High",
    "macro_f1":         "High",
    "weighted_f1":      "High",
    "log_loss":         "Low",
    "precision":        "High",
    "recall":           "High",
    "kappa":            "High",
    "roc_auc":          "High",
    "sentiment_cost":   "Low",
}

def evaluate_model(
        name: str,
        y_true: np.ndarray,
        y_prob: np.ndarray, 
        task_type: str, 
        sentiment_cost_matrix: np.ndarray | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
    """Return a dictionary of metrics for a set of model predictions based on the specified task_type.
    
    Task names are ["sentiment", "topic", "price_movement"].
    """
    metrics: dict[str, Any] = {}
    
    if task_type == "price_movement":
        # In task 3 we predict same- and next-day price movements
        # Evaluate each of those periods
        same_day = evaluate_model(f"{name}_same_day", y_true[:, 0], y_prob[:, 0, :], "price_movement_single_period")
        next_day = evaluate_model(f"{name}_next_day", y_true[:, 1], y_prob[:, 1, :], "price_movement_single_period")

        return {
            "model_name": name, 
            **{f"same_day_{k}": v for k, v in same_day.items() if k is not name}, 
            **{f"next_day_{k}": v for k, v in next_day.items() if k is not name}
        }

    y_pred: np.ndarray = np.argmax(y_prob, axis=-1)
    classes = np.arange(y_prob.shape[1])

    metrics["name"] = name
    metrics["y_prob"] = y_prob
    metrics["y_pred"] = y_pred
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["weighted_f1"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    metrics["precision"] = precision_score(y_true, y_pred, average=None, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, average=None, zero_division=0)
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=classes)
    metrics["log_loss"] = log_loss(y_true, y_prob, labels=classes)

    if task_type == "topic":
        metrics[f"top_k_accuracy (k={top_k})"] = top_k_accuracy_score(y_true, y_prob, k=top_k, labels=classes)
    
    elif task_type == "sentiment":
        # Cohen Kappa score adjusts predictions by chance (natural rate of each class)
        # 0 = random guessing
        # [-1, 0) = worse than random
        # (0, 1] = better than random
        metrics["kappa"] = cohen_kappa_score(y_true, y_pred)
        if sentiment_cost_matrix is not None:
            metrics["sentiment_cost"] = np.sum(sentiment_cost_matrix[y_true, y_pred])
        metrics["class_labels"] = ["bearish", "bullish", "neutral"]
    
    elif task_type in ["price_movement", "price_movement_single_period"]:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr")
        metrics["precision_down"] = metrics["precision"][0]
        metrics["precision_neutral"] = metrics["precision"][1]
        metrics["precision_up"] = metrics["precision"][2]

    return metrics

def compare_models(metrics_list: list[dict]) -> pd.DataFrame:
    """Return a table comparing all metrics for 2+ models on the same task.
    
    Display confusion matrices if they are included in the metrics dict."""
    all_metrics = {
        m["name"]: 
            {
                k: v 
                for k, v in m.items() 
                if isinstance(v, (int, float, np.number)) # skip y_probs, etc.
            } 
        for m in metrics_list
    }
        
    for m in metrics_list:
        if (cm := m.get("confusion_matrix")) is not None:
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=m.get("class_labels"))
            disp.plot(cmap="Blues")
            plt.title(f"Confusion Matrix: {m.get('name', 'Unknown')}")
            plt.show()

    if (df := pd.DataFrame(all_metrics)).empty:
        return df
        
    df = df.round(4)
    df.index.name = "Metric"
    
    cols = df.columns.tolist()
    
    def get_best_model(row: pd.Series) -> str:
        metric = str(row.name)
        goal = next((goal for m, goal in METRIC_GOALS.items() if metric.startswith(m)))
        
        if goal == "High":
            return row[cols].idxmax()
        elif goal == "Low":
            return row[cols].idxmin()
        else: 
            raise RuntimeError(f"Unexpected metric goal: {goal}")

    if (len(cols)) == 2:
        # Show the difference in scores between both models
        df["Δ"] = df[cols[1]] - df[cols[0]]
    else:
        # Show which model scored best - do not show a comparison of the models
        df["Best Model"] = df.apply(get_best_model, axis=1)

    return df
