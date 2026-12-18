import argparse
import random

import sglang
import torch
from transformers import AutoConfig, AutoModelForCausalLM


def _build_model(config_dir: str, model_dir: str) -> None:
    config = AutoConfig.from_pretrained(config_dir)
    config.num_hidden_layers = 2
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    model.save_pretrained(model_dir)


def _logprobs(engine: sglang.Engine, prompts: list[list[int]]) -> tuple[list[float], list[float]]:
    out = engine.generate(
        input_ids=prompts,
        sampling_params={"temperature": 0, "max_new_tokens": 16, "ignore_eos": True},
        return_logprob=True,
        logprob_start_len=0,
    )[0]["meta_info"]
    # the first prompt token has no logprob
    return [x[0] for x in out["input_token_logprobs"][1:]], [x[0] for x in out["output_token_logprobs"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()

    _build_model(args.config_dir, args.model_dir)
    engine = sglang.Engine(
        model_path=args.model_dir,
        skip_tokenizer_init=True,
        enable_deterministic_inference=True,
        attention_backend="flashinfer",
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        mem_fraction_static=0.5,
    )
    print("moe_runner_backend:", engine.get_server_info()["moe_runner_backend"], flush=True)

    rng = random.Random(0)
    vocab = 150000
    target = [rng.randrange(vocab) for _ in range(100)]
    fillers = [[rng.randrange(vocab) for _ in range(rng.randrange(60, 400))] for _ in range(32)]

    alone = _logprobs(engine, [target])
    diverged = []
    for num_fillers in (1, 2, 4, 8, 16, 32):
        batched = _logprobs(engine, [target, *fillers[:num_fillers]])
        for name, a, b in zip(("prefill", "decode"), alone, batched, strict=True):
            num_differ = sum(x != y for x, y in zip(a, b, strict=True))
            if num_differ:
                diverged.append(f"{num_fillers} fillers: {num_differ}/{len(a)} {name} logprobs differ")
    engine.shutdown()

    print("\n".join(diverged) if diverged else "PASS", flush=True)


if __name__ == "__main__":
    main()
