from model_args_utils import load_sibling_model_args


def model_args() -> str:
    # The 15-layer cut of the 754B checkpoint: 7 prelude (3 dense), 4 loop and 4 coda layers, 16 routed experts.
    return load_sibling_model_args(
        __file__, "glm5.4-754B", prelude_layers=7, loop_layers=4, coda_layers=4, num_experts=16
    )
