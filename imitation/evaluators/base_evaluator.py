class MultiEvals:

    def __init__(self, eval_config, trainer, *args, **kwargs):
        self.eval_config = eval_config

        self.eval_list = []
        for evaluator in eval_config.evaluator_configs:
            self.eval_list.append(evaluator.evaluator(eval_config, trainer, **kwargs))

    def evaluate(self, policy):
        for evaluator in self.eval_list:
            evaluator.evaluate(policy)