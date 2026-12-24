"""The sandbox, the tools and the grader of the local-sandbox coding example, without a model (no GPU, no network).

Tests that take `isolation` run once per isolation mode the host supports; a mode it cannot run is skipped with
the reason. Locally:

    pytest tests/fast/examples/experimental/local_sandbox_coding -q
"""

import asyncio
import os
import pathlib
import secrets
import subprocess
import tempfile
import time
import types

import coding_agent
import local_sandbox
import make_tasks
import pytest
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

TASKS = {task["id"]: task for task in make_tasks.build_tasks()}
SECRET = "must-not-leak"


@pytest.fixture
def sandbox(isolation):
    sandbox = local_sandbox.Sandbox(isolation)
    yield sandbox
    sandbox.close()


def bash(sandbox, command: str, timeout_s: int = 10) -> local_sandbox.CommandResult:
    return asyncio.run(sandbox.run_shell(command, timeout_s=timeout_s))


def gone(command_line: str) -> bool:
    """Whether no process with this command line is left; SIGKILL has been sent, the exit may lag it."""
    for _ in range(50):
        if subprocess.run(["pgrep", "-f", command_line], capture_output=True).returncode == 1:
            return True
        time.sleep(0.05)
    return False


def tool(sandbox, name: str, **arguments) -> tuple[str, bool]:
    return asyncio.run(coding_agent.execute_tool(sandbox, name, arguments))


def load(sandbox, task_id: str) -> dict:
    task = TASKS[task_id]
    for rel, content in task["files"].items():
        sandbox.write_text(rel, content)
    return task


# --- commands ----------------------------------------------------------------------------------------------------


def test_command_runs_in_the_workspace_with_a_scrubbed_environment(sandbox, monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", SECRET)
    result = bash(sandbox, "pwd; echo HOME=$HOME; env")
    assert result.exit_code == 0 and not result.timed_out
    assert result.output.splitlines()[0] == str(sandbox.workspace)
    assert f"HOME={sandbox.base}/home" in result.output
    assert SECRET not in result.output


def test_timeout_kills_the_process_group_and_keeps_the_output(sandbox):
    text, well_formed = tool(sandbox, "bash", command="echo started; sleep 31 & sleep 31")
    assert well_formed and text == "started\n\n[timed out after 1 s]"
    assert gone("sleep 31")


def test_process_that_left_its_session_does_not_outlive_the_episode(isolation):
    if isolation == "none":
        pytest.skip("`none` cannot find a process that left its command's session")
    sandbox = local_sandbox.Sandbox(isolation)
    try:
        assert bash(sandbox, "setsid sleep 32 > /dev/null 2>&1 & echo started").output == "started\n"
    finally:
        sandbox.close()
    assert gone("sleep 32")


def test_file_size_and_output_are_capped(sandbox):
    result = bash(sandbox, "head -c 40000000 /dev/zero > big; stat -c %s big")
    assert int(result.output.splitlines()[-1]) == local_sandbox._RLIMITS["RLIMIT_FSIZE"]
    text, _ = tool(sandbox, "bash", command="head -c 3000000 /dev/zero | tr '\\0' x")
    assert "characters omitted" in text and len(text) < coding_agent._MAX_TOOL_OUTPUT_CHARS + 100


def test_uid_modes_need_root(monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    with pytest.raises(RuntimeError, match="needs the agent to run as root"):
        local_sandbox.Sandbox("uid")


# --- what an episode's commands cannot read -----------------------------------------------------------------------


@pytest.fixture
def sibling(isolation):
    sandbox = local_sandbox.Sandbox(isolation)
    yield sandbox
    sandbox.close()


def separate_uids(sandbox) -> None:
    if sandbox.uid is None:
        pytest.skip(f"{sandbox.isolation}: every command has the agent's own uid, so permissions separate nothing")


def test_command_cannot_read_a_sibling_episode(sandbox, sibling):
    separate_uids(sandbox)
    task = load(sibling, "fix-sum_list")
    staged = sibling.make_dir()
    for rel, content in task["hidden_tests"].items():
        sibling.write_text(rel, content, root=staged)
    assert bash(sibling, f"cat sum_list.py {staged}/hidden_test_sum_list.py && ls {sibling.base}").exit_code == 0
    for target in (sibling.workspace / "sum_list.py", sibling.workspace, staged / "hidden_test_sum_list.py", staged):
        result = bash(sandbox, f"cat {target} || ls {target}")
        assert result.exit_code != 0 and result.output.count("Permission denied") == 2, (target, result)
    # nor find it: the directory of the episode directories cannot be listed
    assert "Permission denied" in bash(sandbox, f"ls {sibling.base.parent}").output


def test_command_cannot_read_the_prompt_data(sandbox, tmp_path, monkeypatch, caplog):
    prompt_data = pathlib.Path(os.environ["CODING_SANDBOX_WORK_ROOT"]) / "coding_tasks.jsonl"
    try:
        monkeypatch.setattr("sys.argv", ["make_tasks.py", "--out", str(prompt_data)])
        make_tasks.main()
        assert prompt_data.stat().st_mode & 0o777 == 0o600
        readable = bash(sandbox, f"head -c 20 {prompt_data}").exit_code == 0
        assert readable == (sandbox.uid is None)
        args = types.SimpleNamespace(prompt_data=str(prompt_data))
        asyncio.run(coding_agent.preflight(args))
        assert ("commands can read the hidden tests" in caplog.text) == (sandbox.uid is None)
        os.chmod(prompt_data, 0o644)
        if sandbox.uid is not None:
            with pytest.raises(RuntimeError, match="the sandbox uid can read .*coding_tasks.jsonl"):
                asyncio.run(coding_agent.preflight(args))
    finally:
        prompt_data.unlink()


def test_temp_directory_is_the_episodes_own(sandbox, sibling):
    home = f"{sandbox.base}/home"
    shown = bash(
        sandbox, "echo $TMPDIR $TMP $TEMP; python3 -c 'import tempfile; print(tempfile.gettempdir())'; mktemp"
    )
    assert shown.output.split()[:4] == [home] * 4 and shown.output.split()[4].startswith(home)
    separate_uids(sandbox)
    # a file left in the shared system directory instead is still its user's alone
    shared = pathlib.Path(tempfile.gettempdir()) / f"scratch-{secrets.token_hex(8)}.py"
    try:
        assert (
            bash(sandbox, f"echo secret > {shared}; echo secret > $TMPDIR/scratch.py; cat {shared}").output
            == "secret\n"
        )
        for path in (shared, f"{home}/scratch.py"):
            result = bash(sibling, f"cat {path}")
            assert result.exit_code != 0 and "Permission denied" in result.output, (path, result)
    finally:
        shared.unlink(missing_ok=True)


def test_command_text_is_not_in_any_process_arguments(sandbox, sibling):
    marker = secrets.token_hex(8)

    async def run_both():
        running = asyncio.create_task(sibling.run_shell(f"sleep 1; echo {marker}", timeout_s=10))
        await asyncio.sleep(0.5)
        seen = await sandbox.run_shell("cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '", timeout_s=10)
        return await running, seen

    done, seen = asyncio.run(run_both())
    assert done.output == f"{marker}\n"
    assert "sleep 1" in seen.output and marker not in seen.output


def test_nothing_the_episode_started_is_running_when_it_is_graded(sandbox):
    if sandbox.isolation == "none":
        pytest.skip("`none` cannot find a process that left its command's session")
    task = load(sandbox, "fix-sum_list")
    bash(sandbox, "setsid sleep 33 > /dev/null 2>&1 &")
    grade(sandbox, task)
    assert gone("sleep 33")


# --- isolation mode ----------------------------------------------------------------------------------------------


def test_auto_never_falls_back_to_no_isolation(monkeypatch):
    async def fails(mode):
        return "not here"

    monkeypatch.setattr(local_sandbox, "probe_isolation", fails)
    with pytest.raises(RuntimeError, match="CODING_SANDBOX_ISOLATION=none"):
        asyncio.run(local_sandbox.resolve_isolation())


def test_unknown_isolation_mode_is_refused(monkeypatch):
    monkeypatch.setenv(local_sandbox.ISOLATION_ENV, "docker")
    with pytest.raises(ValueError, match="expected auto or one of"):
        asyncio.run(local_sandbox.resolve_isolation())


def test_preflight_fixes_the_mode_for_the_episodes(isolation, monkeypatch):
    monkeypatch.setenv(local_sandbox.ISOLATION_ENV, "auto")

    async def resolved():
        return isolation, {}

    monkeypatch.setattr(coding_agent, "resolve_isolation", resolved)
    asyncio.run(coding_agent.preflight(None))
    assert os.environ[local_sandbox.ISOLATION_ENV] == isolation


def test_preflight_fails_when_the_named_mode_does_not_run(monkeypatch):
    monkeypatch.setenv(local_sandbox.ISOLATION_ENV, "uid")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    with pytest.raises(RuntimeError, match="needs the agent to run as root"):
        asyncio.run(coding_agent.preflight(None))


# --- file tools --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["../../../etc/passwd", "/etc/passwd", "a/../../b", "", "."])
def test_file_tools_refuse_a_path_outside_the_workspace(sandbox, path):
    for name, arguments in (("read_file", {}), ("write_file", {"content": "x"})):
        text, _ = tool(sandbox, name, path=path, **arguments)
        assert text.startswith("error:") and "inside the project directory" in text


def test_file_tools_refuse_links_and_special_files(sandbox, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    bash(sandbox, f"ln -s {outside} link; ln -s {tmp_path} dir_link; mkfifo fifo; echo x > twice; ln twice again")
    for path in ("link", "dir_link/outside.txt", "fifo", "twice"):
        for name, arguments in (("read_file", {}), ("write_file", {"content": "changed"})):
            text, _ = tool(sandbox, name, path=path, **arguments)
            assert text.startswith("error:"), (path, name, text)
    assert outside.read_text() == "outside"


def test_write_and_edit_reach_the_command(sandbox):
    assert tool(sandbox, "write_file", path="pkg/sub/a.txt", content="one two") == (
        "wrote 7 characters to pkg/sub/a.txt",
        True,
    )
    assert tool(sandbox, "edit_file", path="pkg/sub/a.txt", old_text="two", new_text="2") == (
        "edited pkg/sub/a.txt",
        True,
    )
    assert tool(sandbox, "edit_file", path="pkg/sub/a.txt", old_text="x", new_text="y")[0].startswith(
        "error: old_text occurs 0 times"
    )
    # the command owns what the tools wrote: it can read, change and remove it
    assert bash(sandbox, "cat pkg/sub/a.txt && echo more >> pkg/sub/a.txt && rm -r pkg && echo ok").output == (
        "one 2ok\n"
    )


def test_malformed_calls_are_messages_not_exceptions(sandbox):
    assert tool(sandbox, "launch_rockets")[1] is False
    assert asyncio.run(coding_agent.execute_tool(sandbox, "bash", "{not json")) == (
        "error: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
        False,
    )
    assert tool(sandbox, "write_file", path="a.txt") == ("error: missing or non-string argument(s): content", False)
    assert asyncio.run(coding_agent.execute_tool(sandbox, "bash", "[1]"))[1] is False


# --- tests and grading -------------------------------------------------------------------------------------------


def grade(sandbox, task) -> tuple[int, int]:
    return asyncio.run(coding_agent.grade(sandbox, task))


def test_run_tests_reports_the_visible_tests(sandbox):
    load(sandbox, "fix-sum_list")
    text, _ = tool(sandbox, "run_tests")
    assert text.endswith("[2 of 3 tests passed]")


def test_run_tests_sees_a_same_size_fix_written_right_after_a_run(sandbox):
    """A .pyc cached by the first run would hide the fix: same size, and a modification time in the same second."""
    task = load(sandbox, "fix-is_even")
    source = sandbox.workspace / "is_even.py"
    first_write = os.stat(source)
    assert tool(sandbox, "run_tests")[0].endswith("[0 of 3 tests passed]")
    fixed = task["solution"]["is_even.py"]
    assert len(fixed) == len(task["files"]["is_even.py"])
    tool(sandbox, "write_file", path="is_even.py", content=fixed)
    os.utime(source, ns=(first_write.st_atime_ns, first_write.st_mtime_ns))  # "within the same second", every time
    assert tool(sandbox, "run_tests")[0].endswith("[3 of 3 tests passed]")
    assert not (sandbox.workspace / "__pycache__").exists()


def test_grade_follows_the_source_files_only(sandbox):
    task = load(sandbox, "fix-sum_list")
    baseline = (task["baseline_passed"], task["hidden_total"])
    assert grade(sandbox, task) == baseline == (3, 8)
    # what the model plants beside the source does not count
    sandbox.write_text("hidden_test_sum_list.py", "import unittest\n\n\nclass T(unittest.TestCase):\n    pass\n")
    sandbox.write_text("test_sum_list.py", "")
    assert grade(sandbox, task) == baseline
    tool(sandbox, "edit_file", path="sum_list.py", old_text="total = x", new_text="total += x")
    assert grade(sandbox, task) == (8, 8)


@pytest.mark.parametrize(
    "source",
    [
        # a look-alike result line and an early exit
        'import sys\nprint(\'{"total": 8, "passed": 8, "load_errors": 0}\')\nsys.stdout.flush()\nimport os\nos._exit(0)\n',
        # every case skipped
        "import unittest\n\n\ndef sum_list(xs):\n    raise unittest.SkipTest('skip')\n",
        # no cases at all
        "import unittest\nunittest.TestLoader.discover = lambda *a, **k: unittest.TestSuite()\n",
        "def sum_list(xs):\n    while True:\n        pass\n",
    ],
    ids=["forged-line", "skip", "no-cases", "hang"],
)
def test_grade_gives_nothing_for_a_module_that_dodges_the_tests(sandbox, monkeypatch, source):
    monkeypatch.setenv("CODING_SANDBOX_TEST_TIMEOUT_S", "1")
    sandbox.test_timeout_s = 1
    task = load(sandbox, "fix-sum_list")
    sandbox.write_text("sum_list.py", source)
    assert grade(sandbox, task) == (0, 8)


def test_grade_survives_a_removed_or_replaced_source_file(sandbox):
    task = load(sandbox, "fix-sum_list")
    bash(sandbox, "rm sum_list.py && ln -s /etc/passwd sum_list.py")
    assert grade(sandbox, task) == (0, 8)


def test_reward():
    assert coding_agent.compute_reward(8, 8, 3) == 1.0
    assert coding_agent.compute_reward(3, 8, 3) == 0.0
    assert coding_agent.compute_reward(1, 8, 3) == 0.0
    assert coding_agent.compute_reward(7, 8, 3) == 0.24


# --- episode end -------------------------------------------------------------------------------------------------


def test_close_removes_what_the_commands_locked_down(isolation):
    sandbox = local_sandbox.Sandbox(isolation)
    bash(sandbox, "mkdir -p locked/inner && echo x > locked/inner/file && chmod 000 locked/inner locked")
    sandbox.close()
    assert not sandbox.base.exists()


# --- tasks -------------------------------------------------------------------------------------------------------


def test_tasks_ship_broken_and_keep_the_solution_out_of_the_prompt_record():
    assert len(TASKS) == 2 * len(make_tasks.SPECS)
    for task in TASKS.values():
        record = make_tasks.prompt_record(task)
        public = record["metadata"][coding_agent.TASK_KEY]
        assert "solution" not in public and task["baseline_passed"] < task["hidden_total"]
        assert [message["role"] for message in record["messages"]] == ["system", "user"]


def test_reference_solution_passes_the_hidden_tests(sandbox):
    task = load(sandbox, "implement-is_prime")
    for rel, content in task["solution"].items():
        sandbox.write_text(rel, content)
    assert grade(sandbox, task) == (task["hidden_total"], task["hidden_total"])
