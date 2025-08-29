############ setup ############
class ExperimentSetup():

    def __init__(self, m: dict):
        # common setup
        self.function_set = m['function_set']
        self.test_size = m['test_size']
        self.folder = m["folder"]
        self.dataset = m["dataset"]

        # regressor setup
        self.regressor_generations = m["regressor"]["generations"]
        self.regressor_population_size = m["regressor"]["population_size"]

        # transformer setup
        if "transformer" in m:
            self.transformer = True
            self.transformer_generations = m["transformer"]["generations"]
            self.transformer_population_size = m["transformer"]["population_size"]
        else:
            self.transformer = False
