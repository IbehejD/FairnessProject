############ setup ############
class ExperimentSetup():

    def __init__(self, m: dict):
        # common setup
        self.function_set = m['function_set']
        self.test_size = m['test_size']
        self.folder = m["folder"]
        self.dataset = m["dataset"]

        # regressor setup
        self.regressor_generations = m["regressor"]["generatiosn"]
        # ...

        # transformer setup
        if "transformer" in m:
            self.transformer = True
            self.transformer_generations = m["transformer"]["generations"]
            # ...
        else:
            self.transformer = False
