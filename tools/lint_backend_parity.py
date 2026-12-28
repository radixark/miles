"""Reject launcher and e2e-test code that only one cluster backend honors.

`.claude/rules/cluster-backend-parity.md` owns the rules; this checks the ones the syntax shows.
Run from the repository root: `python3 -m tools.lint_backend_parity`.
"""

import ast
from pathlib import Path

from tools.lint_config_attribute_access import exempted_lines

_ROOTS = (Path("scripts"), Path("tests/e2e"))
_TESTS_ROOT = Path("tests/e2e")
_EXEMPTION = "backend-parity-exempt:"
_RULE = "see .claude/rules/cluster-backend-parity.md"
# the position of num_nodes in each multi-node call, for a caller passing it positionally
_NUM_NODES_POSITION = {"exec_command_multi_node": 2, "convert_checkpoint": 4}
_MULTINODE_POSITION = 3


def main() -> None:
    violations = [message for root in _ROOTS for path in sorted(root.rglob("*.py")) for message in _violations(path)]
    if violations:
        raise SystemExit("\n".join(violations))


def _violations(path: Path) -> list[str]:
    source = path.read_text()
    exemptions = exempted_lines(source, _EXEMPTION)
    is_test = path.is_relative_to(_TESTS_ROOT)
    return [
        f"{path}:{node.lineno}: {problem}; {_RULE}"
        for node in ast.walk(ast.parse(source))
        if (problem := _problem(node, is_test=is_test)) is not None and node.lineno not in exemptions
    ]


def _problem(node: ast.AST, *, is_test: bool) -> str | None:
    if _writes_os_environ(node):
        return (
            "a write to os.environ reaches only this process, never a Kubernetes pod or another node: "
            "put the variable in the command, or in extra_env_vars for the training job"
        )
    if _sets_pythonpath(node):
        return (
            "PYTHONPATH belongs to the backend, and a Kubernetes run refuses it: "
            "hand execute_train the tree as extra_python_paths"
        )
    if isinstance(node, ast.Call) and _misses_num_nodes(node):
        return "Kubernetes cannot count the nodes a multi-node command runs on: pass num_nodes"
    if is_test and isinstance(node, ast.Call) and _builds_launch_config(node):
        return (
            "a config built here keeps the default cluster_backend, Ray, whatever backend the run picks, "
            "so a Kubernetes run starts Ray on its GPU-less driver: build it with from_env(...)"
        )
    return None


def _writes_os_environ(node: ast.AST) -> bool:
    match node:
        case ast.Assign(targets=targets):
            return any(isinstance(target, ast.Subscript) and _is_os_environ(target.value) for target in targets)
        case ast.AugAssign(target=ast.Subscript(value=value)) | ast.AnnAssign(target=ast.Subscript(value=value)):
            return _is_os_environ(value)
        case ast.AugAssign(target=target):
            return _is_os_environ(target)
        case ast.Call(func=ast.Attribute(value=value, attr="update" | "setdefault")):
            return _is_os_environ(value)
        case ast.Call(func=ast.Attribute(value=ast.Name(id="os"), attr="putenv")):
            return True
    return False


def _is_os_environ(node: ast.AST) -> bool:
    match node:
        case ast.Attribute(value=ast.Name(id="os"), attr="environ") | ast.Name(id="environ"):
            return True
    return False


def _sets_pythonpath(node: ast.AST) -> bool:
    match node:
        case ast.Dict(keys=keys):
            return any(isinstance(key, ast.Constant) and key.value == "PYTHONPATH" for key in keys)
        case ast.Call(func=ast.Name(id="dict"), keywords=keywords):
            return any(keyword.arg == "PYTHONPATH" for keyword in keywords)
        case ast.Assign(targets=targets):
            return any(
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "PYTHONPATH"
                for target in targets
            )
    return False


def _builds_launch_config(call: ast.Call) -> bool:
    match call.func:
        case ast.Name(id="ExecuteTrainConfig" | "ScriptArgs") | ast.Attribute(
            attr="ExecuteTrainConfig" | "ScriptArgs"
        ):
            return True
    return False


def _misses_num_nodes(call: ast.Call) -> bool:
    match call.func:
        case ast.Attribute(attr=str(name)) | ast.Name(id=str(name)) if name in _NUM_NODES_POSITION:
            pass
        case _:
            return False
    if any(keyword.arg is None for keyword in call.keywords):
        return False  # a **kwargs splat may carry it
    if name == "convert_checkpoint":
        multinode = _argument(call, "multinode", _MULTINODE_POSITION)
        if multinode is None or (isinstance(multinode, ast.Constant) and multinode.value is False):
            return False
    num_nodes = _argument(call, "num_nodes", _NUM_NODES_POSITION[name])
    return num_nodes is None or (isinstance(num_nodes, ast.Constant) and num_nodes.value is None)


def _argument(call: ast.Call, name: str, position: int) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return call.args[position] if len(call.args) > position else None


if __name__ == "__main__":
    main()
