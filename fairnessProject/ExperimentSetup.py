############ setup ############
class ExperimentSetup():

    def __init__(self, m: dict):
        # common setup
        self.function_set = m['function_set']
        self.test_size = m['test_size']
        self.folder = m["folder"]
        self.dataset = m["dataset"]
        self.fairness = m["fairness"]
        self.interval_nb = m["interval_nb"]
        self.include_protected = m["include_protected"]

        # regressor setup
        self.regressor_generations = m["regressor"]["generations"]
        self.regressor_population_size = m["regressor"]["population_size"]
        self.regressor_tournament_size = m["regressor"]["tournament_size"]
        self.regressor_parsimony_coefficient = m["regressor"]["parsimony_coefficient"]
        self.regressor_p_crossover = m["regressor"]["p_crossover"]
        self.regressor_p_subtree_mutation = m["regressor"]["p_subtree_mutation"]

        # transformer setup
        if "transformer" in m:
            self.transformer = True
            self.transformer_generations = m["transformer"]["generations"]
            self.transformer_population_size = m["transformer"]["population_size"]
            self.transformer_tournament_size = m["transformer"]["tournament_size"]
            self.transformer_parsimony_coefficient = m["transformer"]["parsimony_coefficient"]
            self.transformer_p_crossover = m["transformer"]["p_crossover"]
            self.transformer_p_subtree_mutation = m["transformer"]["p_subtree_mutation"]
        else:
            self.transformer = False
