import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


class FairnessObjective:
    def __init__(self, fairness, interval_nb):
        self.fairness = fairness
        self.interval_nb = interval_nb

    @staticmethod
    def eoo(y, y_pred, sensitive):
        mask_pos = y == 1
        group0 = (sensitive == 0) and mask_pos
        group1 = (sensitive == 1) and mask_pos
        tpr0 = np.average(y_pred[group0] >= 0.5)
        tpr1 = np.average(y_pred[group1] >= 0.5)
        return abs(tpr0 - tpr1)

    @staticmethod
    def fitness(self, X, y, y_pred, w):

        rmse = mean_absolute_error(y, y_pred)
        intervals_nb = self.interval_nb
        if self.fairness:
            tp_p = np.zeros(intervals_nb)
            tn_p = np.zeros(intervals_nb)
            fp_p = np.zeros(intervals_nb)
            fn_p = np.zeros(intervals_nb)
            tp_u = np.zeros(intervals_nb)
            tn_u = np.zeros(intervals_nb)
            fp_u = np.zeros(intervals_nb)
            fn_u = np.zeros(intervals_nb)

            tpr_p = np.zeros(intervals_nb)
            tnr_p = np.zeros(intervals_nb)
            fpr_p = np.zeros(intervals_nb)
            fnr_p = np.zeros(intervals_nb)
            tpr_u = np.zeros(intervals_nb)
            tnr_u = np.zeros(intervals_nb)
            fpr_u = np.zeros(intervals_nb)
            fnr_u = np.zeros(intervals_nb)

            for i in range(intervals_nb):  # !hardoced
                # Calculate interval boundaries
                start = 11 + i * (48 - 11)/intervals_nb
                end = 11 + (i+1) * (48 - 11)/intervals_nb

                # Vectorized computation for each interval
                y = np.asarray(y)
                y_pred = np.asarray(y_pred)
                X = np.asarray(X)
                sensitive = X[:, 1]

                in_interval_y = ((y >= start) & (y < end))
                in_interval_y_pred = ((y_pred >= start) & (y_pred < end))
                gender = X[:, 1] == 1

                # True Positive Rate
                tp_p[i] = np.sum(
                    in_interval_y & in_interval_y_pred & gender)
                tp_u[i] = np.sum(
                    in_interval_y & in_interval_y_pred & ~ gender)
                # True Negative Rate
                tn_p[i] = np.sum(
                    ~ in_interval_y & ~ in_interval_y_pred & gender)
                tn_u[i] = np.sum(
                    ~in_interval_y & ~ in_interval_y_pred & ~ gender)
                # False Positive Rate
                fp_p[i] = np.sum(~ in_interval_y &
                                 in_interval_y_pred & gender)
                fp_u[i] = np.sum(~ in_interval_y &
                                 in_interval_y_pred & ~ gender)
                # False Negative Rate
                fn_p[i] = np.sum(
                    in_interval_y & ~in_interval_y_pred & gender)
                fn_u[i] = np.sum(
                    in_interval_y & ~in_interval_y_pred & ~ gender)

            tpr_p = tp_p / (tp_p + fn_p)
            tnr_p = tn_p / (tn_p + fp_p)
            fpr_p = fp_p / (fp_p + tn_p)
            fnr_p = fn_p / (fn_p + tp_p)
            tpr_u = tp_u / (tp_u + fn_u)
            tnr_u = tn_u / (tn_u + fp_u)
            fpr_u = fp_u / (fp_u + tn_u)
            fnr_u = fn_u / (fn_u + tp_u)

            return [
                rmse,

                np.abs(np.average(tnr_p) - np.average(tnr_u)),
                np.abs(np.average(fpr_p) - np.average(fpr_u)),
                np.abs(np.average(fnr_p) - np.average(fnr_u)),
            ]
        else:
            return [
                rmse
            ]

    def get_objective_function(self):
        return lambda X, y, y_pred, w: FairnessObjective.fitness(self, X, y, y_pred, w)
