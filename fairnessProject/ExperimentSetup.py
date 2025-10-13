############ setup ############
class ExperimentSetup():

    def __init__(self, m: dict):
        # common setup
        self.n_runs = m['n_runs']
        self.function_set = m['function_set']
        self.test_size = m['test_size']
        self.folder = m["folder"]
        self.dataset = m["dataset"]
        self.fairness_criteria = m["fairness_criteria"]
        self.interval_nb = m["interval_nb"]
        self.include_protected = m["include_protected"]

        # regressor setup
        self.generations = m["generations"]
        self.population_size = m["population_size"]
        self.tournament_size = m["tournament_size"]
        self.parsimony_coefficient = m["parsimony_coefficient"]
        self.p_crossover = m["p_crossover"]
        self.p_subtree_mutation = m["p_subtree_mutation"]
        self.p_hoist_mutation = m["p_hoist_mutation"]
        self.p_point_mutation = m["p_point_mutation"]
        self.p_point_replace = m["p_point_replace"]
