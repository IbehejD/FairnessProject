
from sklearn.metrics import r2_score
from gplearn.genetic import SymbolicTransformer, SymbolicRegressor
from sklearn.model_selection import train_test_split
import numpy as np
import time
from datetime import timedelta
import json
import sys

from fairnessProject.ExperimentSetup import *
from fairnessProject.Dataset import Dataset
from fairnessProject.ExperimentSetup import ExperimentSetup


def run_particular_experiment(setup: ExperimentSetup):
    X_train, X_test, y_train, y_test = Dataset(
        setup.dataset,
        setup.test_size).get_dataset()

    ######### Regressing ##########
    gp_regressor = SymbolicRegressor(
        generations=setup.regressor_generations,
        population_size=setup.regressor_population_size,
        hall_of_fame=setup.regressor_hall_of_fame,
        n_components=setup.regressor_n_components,
        function_set=setup.function_set,
        parsimony_coefficient=setup.regressor_parsimony_coefficient,
        random_state=0,
        verbose=1
    )
    gp_regressor.fit(X_train, y_train)

    y_pred = gp_regressor.predict(X_test)
    print(f'R^2 score: {r2_score(y_test, y_pred):.2f}')

    ######### Transforming ##########
    gp_transformer = SymbolicTransformer(
        generations=setup.transformer_generations,
        population_size=setup.transformer_population_size,
        hall_of_fame=setup.transformer_hall_of_fame,
        n_components=setup.transformer_n_components,
        function_set=setup.function_set,
        parsimony_coefficient=setup.transformer_parsimony_coefficient,
        random_state=0,
        verbose=1
    )
    gp_transformer.fit(X_train, y_train)

    gp_features_train = gp_transformer.transform(X_train)
    gp_features_test = gp_transformer.transform(X_test)

    new_X_train = np.hstack((X_train, gp_features_train))
    new_X_test = np.hstack((X_test, gp_features_test))

    ######### Regressing ##########
    gp_regressor = SymbolicRegressor(
        generations=setup.regressor_generations,
        population_size=setup.regressor_population_size,
        hall_of_fame=setup.regressor_hall_of_fame,
        n_components=setup.regressor_n_components,
        function_set=setup.function_set,
        parsimony_coefficient=setup.regressor_parsimony_coefficient,
        random_state=0,
        verbose=1
    )
    gp_regressor.fit(new_X_train, y_train)

    y_pred = gp_regressor.predict(new_X_test)
    print(f'R^2 score: {r2_score(y_test, y_pred):.2f}')


def run_experiment():
    if len(sys.argv) == 1:
        print('No configs given')
        return
    with open(sys.argv[1]) as f:
        m = json.load(f)

    setup = ExperimentSetup(m)

    print(f'Running with config {m} ...')
    start = time.process_time()
    run_particular_experiment(setup)
    end = time.process_time()

    sec = int(round(end - start))
    x = str(timedelta(seconds=sec)).split(':')
    print(
        f'Done in {sec} seconds. Which is {x[0]} hours, {x[1]} minutes and {x[2]} seconds')


if __name__ == "__main__":
    run_experiment()
