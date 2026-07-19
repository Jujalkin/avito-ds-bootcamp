import numpy as np


def avg_precision_at_k(pred_ids, true_ids, k = 10):
    """Вычисляем AP@K для одного запроса"""
    if not true_ids:
        return 0.0
    pred = pred_ids[:k]
    hits = 0
    precision_sum = 0.0
    for i, pid in enumerate(pred, start=1):
        if pid in true_ids:
            hits += 1
            precision_sum += hits / i
    return precision_sum / min(len(true_ids), k)


def mean_avg_precision_at_k(predictions, ground_truth, k=10):
    """Вычисляем MAP@K для всех запросов"""
    ap_list = []
    for pred, true in zip(predictions, ground_truth):
        ap_list.append(avg_precision_at_k(pred, true, k))
    return np.mean(ap_list)