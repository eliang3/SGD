from plan_eval_common import SharedEvalParser, inject_default_extras, run_planner


inject_default_extras([
    ('prefix', 'plans/eval_shared100/cfm_plain'),
    ('suffix', 'shared100_seed42'),
])


class Parser(SharedEvalParser):
    dataset: str = 'maze2d-large-v1'
    method: str = 'cfm'
    safety: str = 'false'
    use_shared_conditions: bool = True


args = Parser().parse_args('plan')
run_planner(args)
