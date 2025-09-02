import numpy as np
from sklearn.metrics import mean_absolute_error
from numba import njit


def fitness(X_protected, y, y_pred, interval_nb, fairness):
    rmse = np.mean(np.abs(y - y_pred))
    intervals_nb = interval_nb
    if fairness:
        # Prepare protected mask
        if X_protected.ndim == 2 and X_protected.shape[1] > 2:
            protected = np.all(X_protected, axis=1)
        else:
            protected = X_protected

        # Prepare interval bins and assign each sample to an interval
        bins = np.linspace(11, 48, intervals_nb + 1)
        y_bins = np.digitize(y, bins) - 1
        y_pred_bins = np.digitize(y_pred, bins) - 1

        # Prepare masks for all intervals at once (shape: [n_samples, intervals_nb])
        idx = np.arange(intervals_nb)
        in_interval_y = (y_bins[:, None] == idx)
        in_interval_y_pred = (y_pred_bins[:, None] == idx)

        # Calculate metrics for all intervals at once (vectorized)
        tp_p = np.count_nonzero(
            in_interval_y & in_interval_y_pred & protected, axis=0)
        tp_u = np.count_nonzero(
            in_interval_y & in_interval_y_pred & ~protected, axis=0)
        tn_p = np.count_nonzero(
            ~in_interval_y & ~in_interval_y_pred & protected, axis=0)
        tn_u = np.count_nonzero(
            ~in_interval_y & ~in_interval_y_pred & ~protected, axis=0)
        fp_p = np.count_nonzero(
            ~in_interval_y & in_interval_y_pred & protected, axis=0)
        fp_u = np.count_nonzero(
            ~in_interval_y & in_interval_y_pred & ~protected, axis=0)
        fn_p = np.count_nonzero(
            in_interval_y & ~in_interval_y_pred & protected, axis=0)
        fn_u = np.count_nonzero(
            in_interval_y & ~in_interval_y_pred & ~protected, axis=0)

        # Avoid division by zero
        tpr_p = tp_p / np.maximum(tp_p + fn_p, 1)
        tnr_p = tn_p / np.maximum(tn_p + fp_p, 1)
        fpr_p = fp_p / np.maximum(fp_p + tn_p, 1)
        fnr_p = fn_p / np.maximum(fn_p + tp_p, 1)
        tpr_u = tp_u / np.maximum(tp_u + fn_u, 1)
        tnr_u = tn_u / np.maximum(tn_u + fp_u, 1)
        fpr_u = fp_u / np.maximum(fp_u + tn_u, 1)
        fnr_u = fn_u / np.maximum(fn_u + tp_u, 1)

        return [
            rmse,
            np.abs(np.average(tnr_p) - np.average(tnr_u)),
            np.abs(np.average(fpr_p) - np.average(fpr_u)),
            np.abs(np.average(fnr_p) - np.average(fnr_u)),
        ]
    else:
        return [rmse]


def get_objective_function(interval_nb, fairness):
    return lambda X, y, y_pred, w: fitness(np.array(X, dtype=np.bool_), np.array(y, dtype=np.float64), np.array(y_pred, dtype=np.float64), np.int(interval_nb), np.bool_(fairness))
