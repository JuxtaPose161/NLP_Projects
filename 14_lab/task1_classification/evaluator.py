"""Метрики оценки классификации токсичного контента."""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class ClassificationEvaluator:
    """Вычисление всех метрик из ТЗ лабораторной."""

    @staticmethod
    def evaluate(y_true, y_pred, y_proba=None) -> dict:
        """Accuracy, Precision, Recall, F1, FPR, AUC-ROC, confusion matrix."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        result = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        if y_proba is not None:
            result["auc_roc"] = roc_auc_score(y_true, y_proba)
        return result

    @staticmethod
    def threshold_analysis(
        y_true,
        y_proba,
        thresholds=None,
    ) -> pd.DataFrame:
        """Метрики при разных порогах уверенности."""
        if thresholds is None:
            thresholds = np.arange(0.10, 0.96, 0.05)
        rows = []
        for t in thresholds:
            y_pred_t = (y_proba >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred_t).ravel()
            rows.append({
                "threshold": round(t, 2),
                "accuracy": accuracy_score(y_true, y_pred_t),
                "precision": precision_score(y_true, y_pred_t, zero_division=0),
                "recall": recall_score(y_true, y_pred_t, zero_division=0),
                "f1": f1_score(y_true, y_pred_t, zero_division=0),
                "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            })
        return pd.DataFrame(rows)

    @staticmethod
    def batch_throughput(classifier, X, n_runs: int = 3) -> dict:
        """Замер скорости предсказания (samples/sec)."""
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            classifier.predict(X)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        avg_time = np.mean(times)
        return {
            "total_samples": X.shape[0],
            "avg_time_sec": round(avg_time, 3),
            "throughput_samples_per_sec": round(X.shape[0] / avg_time),
        }

    @staticmethod
    def update_frequency_estimate(fit_time_sec: float, data_size: int) -> dict:
        """Оценка рекомендуемой частоты переобучения."""
        if fit_time_sec < 60:
            recommendation = "каждый час"
        elif fit_time_sec < 300:
            recommendation = "ежедневно"
        else:
            recommendation = "еженедельно"
        return {
            "training_time_sec": round(fit_time_sec, 1),
            "data_size": data_size,
            "recommended_update": recommendation,
        }
