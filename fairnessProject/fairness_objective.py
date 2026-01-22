import numpy as np
from sklearn.metrics import mean_absolute_error


def fitness(X_protected, y, y_pred, interval_nb, fairness_criteria):

    # clipping predictions to valid range [0, 50]
    y_pred = np.clip(y_pred, a_min=0, a_max=50)

    fitness = []

    not_confuse = {"maes", "mies"}

    # rmse compute
    rmse = np.mean(np.abs(y - y_pred))
    fitness.append(rmse)

    if len(fairness_criteria):
        # Prepare protected mask
        if X_protected.ndim == 2 and X_protected.shape[1] > 2:
            protected = np.all(X_protected, axis=1)
        else:
            protected = X_protected

        if not (all(x in not_confuse for x in fairness_criteria)):
            protected = np.tile(protected[:, np.newaxis], (1, interval_nb))
            # Prepare interval bins and assign each sample to an interval
            bins = np.linspace(0, 50, interval_nb + 1)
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
            mask = (tp_p != 0)
            tpr_p = np.zeros_like(tp_p, dtype=float)
            tpr_p[mask] = tp_p[mask] / (tp_p[mask] + fn_p[mask])
            tpr_p = np.average(tpr_p)

            mask = (tn_p != 0)
            tnr_p = np.zeros_like(tn_p, dtype=float)
            tnr_p[mask] = tn_p[mask] / (tn_p[mask] + fp_p[mask])
            tnr_p = np.average(tnr_p)

            mask = (fp_p != 0)
            fpr_p = np.zeros_like(fp_p, dtype=float)
            fpr_p[mask] = fp_p[mask] / (fp_p[mask] + tn_p[mask])
            fpr_p = np.average(fpr_p)

            mask = (fn_p != 0)
            fnr_p = np.zeros_like(fn_p, dtype=float)
            fnr_p[mask] = fn_p[mask] / (fn_p[mask] + tp_p[mask])
            fnr_p = np.average(fnr_p)

            mask = (tp_u != 0)
            tpr_u = np.zeros_like(tp_u, dtype=float)
            tpr_u[mask] = tp_u[mask] / (tp_u[mask] + fn_u[mask])
            tpr_u = np.average(tpr_u)

            mask = (tn_u != 0)
            tnr_u = np.zeros_like(tn_u, dtype=float)
            tnr_u[mask] = tn_u[mask] / (tn_u[mask] + fp_u[mask])
            tnr_u = np.average(tnr_u)

            mask = (fp_u != 0)
            fpr_u = np.zeros_like(fp_u, dtype=float)
            fpr_u[mask] = fp_u[mask] / (fp_u[mask] + tn_u[mask])
            fpr_u = np.average(fpr_u)

            mask = (fn_u != 0)
            fnr_u = np.zeros_like(fn_u, dtype=float)
            fnr_u[mask] = fn_u[mask] / (fn_u[mask] + tp_u[mask])
            fnr_u = np.average(fnr_u)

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
            abad = np.abs(0.5 * (tpr_p + tnr_p)
                          - 0.5 * (tpr_u + tnr_u))

            fitness.append(abad)

        if "mse_diff" in fairness_criteria:
            size = protected.shape[0]
            if protected.shape[1] != 0:
                protected_flatten = np.resize(protected[:, 0], (size,))
            else:
                protected_flatten = np.resize(protected, (size,))

            mse_p = np.mean((y[protected_flatten] - y_pred[protected_flatten])
                            ** 2) if np.any(protected_flatten) else 0.0
            mse_u = np.mean((y[~protected_flatten] - y_pred[~protected_flatten])
                            ** 2) if np.any(~protected_flatten) else 0.0
            mse_diff = np.abs(mse_p - mse_u)
            fitness.append(mse_diff)

        if "mae_diff" in fairness_criteria:
            size = protected.shape[0]
            if protected.shape[1] != 0:
                protected_flatten = np.resize(protected[:, 0], (size,))
            else:
                protected_flatten = np.resize(protected, (size,))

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
