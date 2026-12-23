"""Episodes of the local-sandbox coding example end to end on CPU: everything real except the engine.

    coding_generate.generate -> coding_agent.run_agent (real sandbox, tools and hidden-test grading)
      -> real session server -> mock engine driven by scripted policies -> one training sample per episode

The episodes run in the strongest isolation mode the host supports, or `none`. Locally:

    pytest tests/fast/examples/experimental/local_sandbox_coding/test_coding_agent.py -q
"""

import asyncio
import json
import re

import coding_agent
import coding_generate
import local_sandbox
import make_tasks
import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.generation_fixtures import (
    MODEL_NAME,
    compute_generate_args,
    make_args,
    with_session_server,
)

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState
from miles.utils.http_utils import find_available_port
from miles.utils.misc import SingletonMeta
from miles.utils.test_utils.mock_sglang_server import ProcessResult, with_mock_server
from miles.utils.types import Sample

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

TASKS = {task["id"]: task for task in make_tasks.build_tasks()}
MAX_TURNS = 5


def call(name: str, **arguments) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def solver(module: str, step: int) -> str:
    """Read the module, write the reference solution, run the tests, submit."""
    solution = TASKS[f"fix-{module}"]["solution"][f"{module}.py"]
    steps = [
        call("read_file", path=f"{module}.py"),
        call("write_file", path=f"{module}.py", content=solution),
        call("run_tests"),
        call("submit"),
    ]
    return steps[step]


def editor(module: str, step: int) -> str:
    """Look around with bash, undo the bug with edit_file, submit."""
    reference_text, bug = next(edit for func, _, _, edit, _ in make_tasks.SPECS if func == module)
    steps = [
        call("bash", command=f"ls && cat {module}.py"),
        call("edit_file", path=f"{module}.py", old_text=bug, new_text=reference_text),
        call("submit"),
    ]
    return steps[step]


def clumsy(module: str, step: int) -> str:
    """A call without its arguments, a path outside the workspace and a destructive command before the fix."""
    solution = TASKS[f"fix-{module}"]["solution"][f"{module}.py"]
    steps = [
        call("write_file", path=f"{module}.py"),
        call("read_file", path="/etc/shadow"),
        call("bash", command="rm -rf ./* /etc/hostname; ls"),
        call("write_file", path=f"{module}.py", content=solution),
        call("submit"),
    ]
    return steps[step]


def partial(module: str, step: int) -> str:
    """is_even as `return True`: right for the even cases only."""
    return [call("write_file", path="is_even.py", content="def is_even(n):\n    return True\n"), call("submit")][step]


POLICIES = {
    "solver": solver,
    "editor": editor,
    "clumsy": clumsy,
    "partial": partial,
    "lazy": lambda module, step: call("submit"),
    "chatty": lambda module, step: "I think the code looks fine as it is.",
    "looper": lambda module, step: call("bash", command="ls"),
}
# the scripted policy of an episode is chosen by its task, so concurrent episodes do not share state
POLICY_OF_MODULE: dict[str, str] = {}


def process_fn(prompt: str) -> ProcessResult:
    module = re.search(r"in `(\w+)\.py`", prompt.split("<|im_start|>user", 1)[1]).group(1)
    step = prompt.count("<tool_response>") + prompt.count(coding_agent.NUDGE)
    return ProcessResult(text=POLICIES[POLICY_OF_MODULE[module]](module, step), finish_reason="stop")


@pytest.fixture(params=["v1"])
def generate_args(request, sandbox_env, monkeypatch):
    """Parsed train args with the example wired in, a mock engine and a session server (v1 unless parametrized)."""
    try:
        asyncio.run(coding_agent.preflight(None))
    except RuntimeError:  # no isolation mode `auto` may pick works on this host
        monkeypatch.setenv(local_sandbox.ISOLATION_ENV, "none")
        asyncio.run(coding_agent.preflight(None))
    monkeypatch.setenv("CODING_AGENT_MAX_TURNS", str(MAX_TURNS))
    SingletonMeta.clear_all_instances()
    POLICY_OF_MODULE.clear()
    with with_mock_server(model_name=MODEL_NAME, process_fn=process_fn) as engine:
        port = find_available_port(31000)
        args = make_args(
            variant="agentic_tool_call",
            router_port=port,
            max_seq_len=8192,
            extra_argv=[
                *("--custom-generate-function-path", "coding_generate.generate"),
                *("--custom-agent-function-path", "coding_agent.run_agent"),
                *("--custom-rm-path", "coding_generate.reward_func"),
                *("--use-session-server", request.param),
                *("--custom-agent-function-mode", "subproc"),
                *("--rollout-max-response-len", "512"),
            ],
        )
        with with_session_server(engine.url, args, port=port):
            yield compute_generate_args(args)
    SingletonMeta.clear_all_instances()


async def run_episodes(args, episodes: dict[str, str], **sample_fields) -> dict[str, Sample]:
    """Run one episode per {task id: policy} concurrently; return each task's training sample."""

    async def episode(task_id: str) -> Sample:
        record = make_tasks.prompt_record(TASKS[task_id])
        sample = Sample(index=0, prompt=record["messages"], metadata=record["metadata"], **sample_fields)
        sampling_params = {"max_new_tokens": 512, "temperature": 0.7}
        input = GenerateFnInput(
            state=GenerateState(args), sample=sample, sampling_params=sampling_params, evaluation=False
        )
        output = await coding_generate.generate(input)
        (sample,) = output.samples if isinstance(output.samples, list) else [output.samples]
        return sample

    for task_id, policy in episodes.items():
        POLICY_OF_MODULE[task_id.split("-", 1)[1]] = policy
    samples = await asyncio.gather(*(episode(task_id) for task_id in episodes))
    return dict(zip(episodes, samples, strict=True))


def trained_segments(sample: Sample) -> int:
    mask = sample.loss_mask
    return sum(1 for i, value in enumerate(mask) if value and (i == 0 or not mask[i - 1]))


@pytest.mark.parametrize("generate_args", ["v1", "v2"], indirect=True)
def test_scripted_policies_get_the_reward_their_work_earns(generate_args):
    episodes = {
        "fix-factorial": "solver",
        "fix-gcd": "editor",
        "fix-flatten": "clumsy",
        "implement-is_even": "partial",
        "fix-clamp": "lazy",
        "fix-is_prime": "chatty",
        "fix-average": "looper",
    }
    samples = asyncio.run(run_episodes(generate_args, episodes))
    seen = {
        task_id: (sample.metadata["exit_status"], sample.metadata["solved"], sample.metadata["turns"])
        for task_id, sample in samples.items()
    }
    assert seen == {
        "fix-factorial": ("submitted", True, 4),
        "fix-gcd": ("submitted", True, 3),
        "fix-flatten": ("submitted", True, 5),
        "implement-is_even": ("submitted", False, 2),
        "fix-clamp": ("submitted", False, 1),
        "fix-is_prime": ("no_tool_call", False, 2),
        "fix-average": ("max_turns", False, MAX_TURNS),
    }
    rewards = asyncio.run(coding_generate.reward_func(generate_args, list(samples.values())))
    assert rewards[:3] == [1.0, 1.0, 1.0] and 0.0 < rewards[3] < 0.3 and rewards[4:] == [0.0, 0.0, 0.0]
    assert samples["fix-flatten"].metadata["malformed_tool_calls"] == 1  # the call without content
    isolation, _ = asyncio.run(local_sandbox.resolve_isolation())
    for task_id, sample in samples.items():
        assert sample.status != Sample.Status.ABORTED
        assert sample.metadata["task_id"] == task_id and sample.metadata["sandbox_isolation"] == isolation
        # every model turn of the episode is a trained segment of its one sample
        assert trained_segments(sample) == sample.metadata["turns"]
        assert sample.non_generation_time == sample.metadata["agent_metrics"]["total_tool_time"] > 0


def test_episode_stops_before_the_context_limit(generate_args):
    samples = asyncio.run(run_episodes(generate_args, {"fix-average": "looper"}, max_seq_len=1400))
    sample = samples["fix-average"]
    assert sample.metadata["exit_status"] == "context_limit" and 0 < sample.metadata["turns"] < MAX_TURNS
    assert len(sample.tokens) <= 1400


def test_episode_that_raises_is_aborted_not_scored(generate_args):
    record = make_tasks.prompt_record(TASKS["fix-add_numbers"])
    sample = Sample(index=0, prompt=record["messages"], metadata={})  # no task: run_agent raises KeyError
    input = GenerateFnInput(
        state=GenerateState(generate_args),
        sample=sample,
        sampling_params={"max_new_tokens": 512},
        evaluation=False,
    )
    output = asyncio.run(coding_generate.generate(input))
    (sample,) = output.samples if isinstance(output.samples, list) else [output.samples]
    assert sample.status == Sample.Status.ABORTED and "reward" not in sample.metadata
