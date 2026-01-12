from fairnessProject.gplearn.genetic import SymbolicRegressor
from fairnessProject.gplearn.fitness import make_fitness
from sklearn.model_selection import train_test_split
import numpy as np
import time
from datetime import timedelta
import json
import sys
import csv

from fairnessProject.ExperimentSetup import *
from fairnessProject.Dataset import Dataset
from fairnessProject.ExperimentSetup import ExperimentSetup
from fairnessProject.fairness_objective import *


def run_particular_experiment(setup: ExperimentSetup, run: int):
    X_train, X_train_protected, X_test, X_test_protected, y_train, y_test = Dataset(
        setup.dataset,
        setup.test_size,
        setup.include_protected).get_dataset()

    objective_function = make_fitness(
        function=get_objective_function(setup.interval_nb, setup.fairness_criteria), greater_is_better=False)

    ######### Regressing ##########
    gp_regressor = SymbolicRegressor(
        metric=objective_function,
        generations=setup.generations,
        population_size=setup.population_size,
        tournament_size=setup.tournament_size,
        parsimony_coefficient=setup.parsimony_coefficient,
        p_crossover=setup.p_crossover,
        p_hoist_mutation=setup.p_hoist_mutation,
        p_point_mutation=setup.p_point_mutation,
        p_point_replace=setup.p_point_replace,
        p_subtree_mutation=setup.p_subtree_mutation,
        random_state=run,  # Keep "None" so the seed changes each time
        verbose=1,
        n_jobs=8,
        folder=setup.folder+"_"+str(run),
        criterias=setup.fairness_criteria
    )
    gp_regressor.fit(X_train, X_train_protected, y_train)
    print(f"Best symbolic solution: {gp_regressor._program}")

    y_pred = gp_regressor.predict(X_test, X_test_protected)
    # clipping predictions to valid range [0, 50]
    y_pred = np.clip(y_pred, a_min=0, a_max=50)
    fit_val = np.mean(np.abs(y_test - y_pred))
    print(f'MSE score: {fit_val:.2f}')

    other_score = []

    if setup.interval_nb == 0:
        for i, interval in enumerate([3, 5, 10]):
            other_score.append(
                fitness(
                    np.asarray(X_test_protected, dtype=bool).flatten(),
                    y_test.flatten(),
                    y_pred.flatten(),
                    interval,
                    ["tpr", "tnr", "fpr", "fnr", "eoo",
                        "eo", "abad", "mse_diff", "mae_diff"]
                )
            )
    else:
        other_score.append(
            fitness(
                np.asarray(X_test_protected, dtype=bool).flatten(),
                y_test.flatten(),
                y_pred.flatten(),
                setup.interval_nb,
                ["tpr", "tnr", "fpr", "fnr", "eoo", "eo", "abad"]
            )
        )

    print(f'other score: {other_score}')
    print(f'Formula discovered: {gp_regressor._program}')

    # LOG final fitness
    with open("results/"+setup.folder+"_"+str(run)+"/fit.csv", mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["length", "program_str",
                        "fitness", "tpr", "tnr", "fpr", "fnr", "eoo", "eo", "abad", "mse_diff", "mae_diff"])

        for i in range(len(other_score)):
            writer.writerow(
                [gp_regressor._program.length_, str(gp_regressor._program), fit_val]+other_score[i][1:])

    # LOG predictions
    with open("results/"+setup.folder+"_"+str(run)+"/check.csv", mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["X_test", "X_test_protected", "y_test", "y_pred"])
        for i in range(len(X_test)):
            writer.writerow(
                [X_test[i][0], X_test_protected[i][0], y_test[i][0], y_pred[i]])

    # print(f'MAE: {}')

    # gp_features_train = gp_transformer.transform(X_train)
    # gp_features_test = gp_transformer.transform(X_test)

    # new_X_train = np.hstack((X_train, gp_features_train))
    # new_X_test = np.hstack((X_test, gp_features_test))


def run_experiment():
    if len(sys.argv) == 1:
        print('No configs given')
        return
    with open(sys.argv[1]) as f:
        m = json.load(f)

    setup = ExperimentSetup(m)

    for run in range(setup.n_runs):
        print(f'Running with config {m} ...')
        start = time.process_time()
        run_particular_experiment(setup, run)
        end = time.process_time()

        sec = int(round(end - start))
        x = str(timedelta(seconds=sec)).split(':')

        print(
            f'Done in {sec} seconds. Which is {x[0]} hours, {x[1]} minutes and {x[2]} seconds')


if __name__ == "__main__":
    run_experiment()
