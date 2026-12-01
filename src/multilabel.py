"""다중 레이블 확률을 정답 집합으로 바꾸고 공통 평가 지표를 계산한다."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, roc_auc_score


def select_labels(probabilities, threshold=0.5):
    scores = np.asarray(probabilities)
    selected = scores >= threshold
    empty = ~selected.any(axis=1)
    selected[np.flatnonzero(empty), scores[empty].argmax(axis=1)] = True
    return selected


def evaluate_labels(actual, probabilities, threshold=0.5):
    actual = np.asarray(actual, dtype=bool)
    predicted = select_labels(probabilities, threshold)
    auc = [
        roc_auc_score(actual[:, i], probabilities[:, i])
        for i in range(actual.shape[1])
        if actual[:, i].any() and not actual[:, i].all()
    ]
    return {
        "acc": float(accuracy_score(actual, predicted)),
        "label_accuracy": float(1 - hamming_loss(actual, predicted)),
        "f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "micro_f1": float(
            f1_score(actual, predicted, average="micro", zero_division=0)
        ),
        "auc": float(np.mean(auc)) if auc else None,
        "auc_classes": len(auc),
        "y_true": actual,
        "y_pred": predicted,
    }
