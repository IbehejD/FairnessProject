import numpy as np
from sklearn.metrics import mean_absolute_error


def fitness(X_protected, y, y_pred, interval_nb, fairness_criteria):
    fitness = []

    # rmse compute
    rmse = np.mean(np.abs(y - y_pred))
    fitness.append(rmse)

    if len(fairness_criteria):
        # Prepare protected mask
        if X_protected.ndim == 2 and X_protected.shape[1] > 2:
            protected = np.all(X_protected, axis=1)
        else:
            protected = X_protected

        # Prepare interval bins and assign each sample to an interval
        bins = np.linspace(11, 48, interval_nb + 1)
        y_bins = np.digitize(y, bins) - 1
        y_pred_bins = np.digitize(y_pred, bins) - 1

        # Prepare masks for all intervals at once (shape: [n_samples, interval_nb])
        idx = np.arange(interval_nb)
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

        # Computing rates
        tpr_p = np.average(tp_p / (tp_p + fn_p))
        tnr_p = np.average(tn_p / (tn_p + fp_p))
        fpr_p = np.average(fp_p / (fp_p + tn_p))
        fnr_p = np.average(fn_p / (fn_p + tp_p))
        tpr_u = np.average(tp_u / (tp_u + fn_u))
        tnr_u = np.average(tn_u / (tn_u + fp_u))
        fpr_u = np.average(fp_u / (fp_u + tn_u))
        fnr_u = np.average(fn_u / (fn_u + tp_u))

        # Computing fairness criteria

        if "tpr" in fairness_criteria:
            tpr = np.abs(tpr_p - tpr_u)
            fitness.append(tpr)

        if "tnr" in fairness_criteria:
            tnr = np.abs(tnr_p - tnr_u)
            fitness.append(tnr)

        if "fpr" in fairness_criteria:
            fpr = np.abs(fpr_p - fpr_u)
            fitness.append(fpr)

        if "fnr" in fairness_criteria:
            fnr = np.abs(fnr_p - fnr_u)
            fitness.append(fnr)

        if "eoo" in fairness_criteria:
            eoo = np.abs(tpr_p - tpr_u)
            fitness.append(eoo)

        if "eo" in fairness_criteria:
            eo = 0.5*(
                np.abs(fpr_p-fpr_u)
                + np.abs(tpr_p-tpr_u))
            fitness.append(eo)

        if "abad" in fairness_criteria:
            abad = 0.5*(
                np.abs((tpr_p-tnr_p)
                       + (tpr_u-tnr_u)))
            fitness.append(abad)

        if "mse_diff" in fairness_criteria:
            protected_flatten = protected.flatten()
            mse_p = np.mean((y[protected_flatten] - y_pred[protected_flatten])
                            ** 2) if np.any(protected_flatten) else 0.0
            mse_u = np.mean((y[~protected_flatten] - y_pred[~protected_flatten])
                            ** 2) if np.any(~protected_flatten) else 0.0
            mse_diff = np.abs(mse_p - mse_u)
            fitness.append(mse_diff)

        if "mae_diff" in fairness_criteria:
            protected_flatten = protected.flatten()
            mae_p = np.mean(
                np.abs(y[protected_flatten] - y_pred[protected_flatten])) if np.any(protected_flatten) else 0.0
            mae_u = np.mean(
                np.abs(y[~protected_flatten] - y_pred[~protected_flatten])) if np.any(~protected_flatten) else 0.0
            mae_diff = np.abs(mae_p - mae_u)
            fitness.append(mae_diff)

    return fitness

    # return [
    #     rmse,
    #     np.abs(np.average(tnr_p) - np.average(tnr_u)),
    #     np.abs(np.average(fpr_p) - np.average(fpr_u)),
    #     np.abs(np.average(fnr_p) - np.average(fnr_u)),
    # ]


def get_objective_function(interval_nb, fairness):
    return lambda X, y, y_pred, w: fitness(np.array(X, dtype=np.bool_), np.array(y, dtype=np.float64), np.array(y_pred, dtype=np.float64), np.int(interval_nb), fairness)
