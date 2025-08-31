import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


class FairnessObjective:
    def __init__(self, fairness):
        self.fairness = fairness

    @staticmethod
    def eoo(y, y_pred, sensitive):
        mask_pos = y == 1
        group0 = (sensitive == 0) & mask_pos
        group1 = (sensitive == 1) & mask_pos
        tpr0 = np.average(y_pred[group0] >= 0.5)
        tpr1 = np.average(y_pred[group1] >= 0.5)
        return abs(tpr0 - tpr1)

    @staticmethod
    def fitness(self, X, y, y_pred, w):

        rmse = mean_absolute_error(y, y_pred)
        intervals_nb = 10
        if self.fairness:
            tpr_p = np.zeros(intervals_nb)
            tnr_p = np.zeros(intervals_nb)
            fpr_p = np.zeros(intervals_nb)
            fnr_p = np.zeros(intervals_nb)
            tpr_u = np.zeros(intervals_nb)
            tnr_u = np.zeros(intervals_nb)
            fpr_u = np.zeros(intervals_nb)
            fnr_u = np.zeros(intervals_nb)

            for i in range(intervals_nb):
                # Calculate interval boundaries
                start = i * 5
                end = (i + 1) * 5

                # Vectorized computation for each interval
                y = np.asarray(y)
                y_pred = np.asarray(y_pred)
                X = np.asarray(X)
                sensitive = X[:, 1]

                start = i * 5
                end = (i + 1) * 5

                in_interval_y = (y >= start) & (y < end)
                in_interval_y_pred = (y_pred >= start) & (y_pred < end)

                # For gender == 1 (privileged)
                gender_p = sensitive == 1
                # For gender != 1 (unprivileged)
                gender_u = sensitive != 1

                # True Positive Rate
                tpr_p[i] = np.sum(
                    in_interval_y & in_interval_y_pred & gender_p)
                tpr_u[i] = np.sum(
                    in_interval_y & in_interval_y_pred & gender_u)
                # True Negative Rate
                tnr_p[i] = np.sum(
                    in_interval_y & ~in_interval_y_pred & gender_p)
                tnr_u[i] = np.sum(
                    in_interval_y & ~in_interval_y_pred & gender_u)
                # False Positive Rate
                fpr_p[i] = np.sum(~in_interval_y & ~
                                  in_interval_y_pred & gender_p)
                fpr_u[i] = np.sum(~in_interval_y & ~
                                  in_interval_y_pred & gender_u)
                # False Negative Rate
                fnr_p[i] = np.sum(
                    ~in_interval_y & in_interval_y_pred & gender_p)
                fnr_u[i] = np.sum(
                    ~in_interval_y & in_interval_y_pred & gender_u)
            return [
                rmse,
                np.abs(np.average(tpr_p) - np.average(tpr_u)),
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
