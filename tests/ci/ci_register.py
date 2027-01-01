import ast
import glob
import warnings
from dataclasses import dataclass, field
from enum import Enum, auto

from tests.ci.ci_policy import NIGHTLY_CADENCE, REGULAR_CADENCE, TEST_CADENCES
from tests.ci.hardware import CLUSTER_BACKENDS, CUDA_STAGES, KNOWN_ARCHES, auto_arch
from tests.ci.labels import KNOWN_LABELS, PERF_LABEL

__all__ = [
    "CPU_FAST_EST_TIME_LIMIT_S",
    "HWBackend",
    "CIRegistry",
    "collect_tests",
    "discover_ci_files",
    "file_timeout",
    "register_cpu_ci",
    "register_cuda_ci",
    "register_rocm_ci",
    "ut_parse_one_file",
]

CPU_FAST_EST_TIME_LIMIT_S = 30

# Only these two parameters may be passed positionally; everything else
# (labels, cadence, disabled) is keyword-only.
_POSITIONAL_PARAMS = ("est_time", "suite")

# All accepted keyword arguments (in addition to the positional pair above).
# `hardware` is CUDA-only; CPU has no GPU generation and ROCm is a separate
# backend rather than a CUDA arch.
_VALID_KWARGS = frozenset(
    {"est_time", "suite", "labels", "cadence", "nightly", "disabled", "hardware", "num_gpus", "cluster_backends"}
)

_REGISTER_NAMES = frozenset({"register_cpu_ci", "register_cuda_ci", "register_rocm_ci"})

_UNSET = object()


class HWBackend(Enum):
    CPU = auto()
    CUDA = auto()
    ROCM = auto()
    TPU = auto()


@dataclass
class CIRegistry:
    backend: HWBackend
    filename: str
    est_time: float
    suite: str
    labels: list[str] = field(default_factory=list)
    # GPU generations this test supports; CUDA only, always non-empty there.
    hardware: list[str] = field(default_factory=list)
    cadence: str = REGULAR_CADENCE  # one of TEST_CADENCES
    disabled: str | None = None  # None = enabled, string = disabled reason
    # True only when collect_tests synthesized this entry by directory
    # convention (currently for tests/fast/ files that declare no register
    # call); False for every entry parsed from a register_*_ci() call.
    implicit: bool = False
    num_gpus: int | None = None
    # Cluster backends this test runs on; CUDA only, every backend unless the registration narrows it.
    cluster_backends: tuple[str, ...] = CLUSTER_BACKENDS

    @property
    def required_gpus(self):
        # Older source snapshots declare their GPU budget through the home suite.
        return self.num_gpus if self.num_gpus is not None else CUDA_STAGES[self.suite].num_gpus


def file_timeout(est_time: float, labels, timeout_per_file: float):
    """Time limit of one test file: 1.25 x est_time, at least `timeout_per_file` unless labeled `perf`."""
    estimate_limit = int(est_time * 1.25)
    return estimate_limit if PERF_LABEL in labels else max(timeout_per_file, estimate_limit)


def register_cpu_ci(
    est_time: float,
    suite: str,
    *,
    labels: list[str] | None = None,
    cadence: str = REGULAR_CADENCE,
    nightly: bool = False,
    disabled: str | None = None,
):
    """Marker for CPU CI registration (parsed via AST; runtime no-op).

    Estimates above 30 seconds require `stage-b-cpu` and at least one domain
    label; `perf` is not one. A shorter test without a domain label is
    always-on in every run that admits its cadence. A domain label gates the
    test on the resolved domain scope; a PR can include `<x>` with
    `run-ci-<x>`, while broad scopes include many domain labels at once.

    `cadence` is the narrowest cadence that runs the test, for every backend:
    `"regular"` tests run in every cadence, `"nightly"` tests in nightly, weekly
    and release runs, `"weekly"` tests in weekly and release runs only.
    `nightly=True` is the older spelling of `cadence="nightly"`, still accepted for
    PRs opened before `cadence` existed.
    """
    return None


def register_cuda_ci(
    est_time: float,
    suite: str,
    *,
    labels: list[str],
    hardware: list[str],
    num_gpus: int | None = None,
    cluster_backends: list[str] | None = None,
    cadence: str = REGULAR_CADENCE,
    nightly: bool = False,
    disabled: str | None = None,
):
    """Marker for CUDA CI registration (parsed via AST; runtime no-op).

    `labels` must contain at least one domain label so GPU tests run only when
    an explicit or broad scope selects them.

    `hardware` lists the GPU generations whose kernels and precision paths this
    test supports, e.g. `["hopper", "blackwell"]`. It is required: a default
    would silently claim a capability nobody decided. `suite` must name a stage
    on the first supported arch, so a test's home stage is where it runs when
    nothing asks for a different one. `num_gpus` is the smallest allocation that
    preserves all cases; B200 jobs allocate this count independently of the stage.

    `cluster_backends` narrows the cluster backends the test runs on, e.g.
    `["kubernetes"]` for a test that needs the cluster itself. Omitted, the test
    runs on every backend, and a run selects it in a stage only when the backend
    that stage runs is one of these.
    """
    return None


def register_rocm_ci(
    est_time: float,
    suite: str,
    *,
    labels: list[str],
    cadence: str = REGULAR_CADENCE,
    nightly: bool = False,
    disabled: str | None = None,
):
    """Marker for ROCm CI registration (parsed via AST; runtime no-op).

    `labels` must contain at least one domain label so GPU tests run only when
    an explicit or broad scope selects them.

    """
    return None


_REGISTER_BACKEND_MAP = {
    "register_cpu_ci": HWBackend.CPU,
    "register_cuda_ci": HWBackend.CUDA,
    "register_rocm_ci": HWBackend.ROCM,
}


def _extract_constant(node: ast.AST) -> object:
    """Return the literal value of an ast.Constant; otherwise return _UNSET.

    Sentinel return (instead of raising) lets callers compose richer error
    messages with parameter names and file paths.
    """
    if isinstance(node, ast.Constant):
        return node.value
    return _UNSET


def _extract_list_constant(node: ast.AST, *, context: str = "value") -> list:
    """Return a list of literal string constants from `ast.List`.

    Accepts `None` (as `ast.Constant(None)`) and treats it as an empty list,
    so callers may write `labels=None` interchangeably with `labels=[]`.

    Raises ValueError when the node is neither a list literal of string
    constants nor a literal `None`.
    """
    if isinstance(node, ast.Constant) and node.value is None:
        return []
    if not isinstance(node, ast.List):
        raise ValueError(f"{context} must be a list of string literals or None (got {type(node).__name__})")
    out: list = []
    for elt in node.elts:
        v = _extract_constant(elt)
        if v is _UNSET:
            raise ValueError(f"{context} must be a list of string literals (non-literal element)")
        if not isinstance(v, str):
            raise ValueError(f"{context} must be a list of string literals (got {type(v).__name__} element)")
        out.append(v)
    return out


class RegistryVisitor(ast.NodeVisitor):
    def __init__(self, filename: str, *, known_labels=KNOWN_LABELS):
        self.filename = filename
        self.known_labels = known_labels
        self.registries: list[CIRegistry] = []

    def _parse_call_args(self, func_call: ast.Call, func_name: str) -> CIRegistry:
        if any(isinstance(arg, ast.Starred) for arg in func_call.args):
            raise ValueError(f"{self.filename}: starred arguments are not supported in {func_name}()")

        if len(func_call.args) > len(_POSITIONAL_PARAMS):
            raise ValueError(
                f"{self.filename}: too many positional arguments in {func_name}(); "
                f"only {list(_POSITIONAL_PARAMS)} may be positional "
                f"(labels and later are keyword-only)"
            )

        parsed: dict[str, object] = {}

        for name, arg in zip(_POSITIONAL_PARAMS, func_call.args, strict=False):
            v = _extract_constant(arg)
            if v is _UNSET:
                raise ValueError(f"{self.filename}: {name} in {func_name}() must be a literal constant")
            parsed[name] = v

        for kw in func_call.keywords:
            if kw.arg is None:
                raise ValueError(f"{self.filename}: **kwargs are not supported in {func_name}()")
            if kw.arg in parsed:
                raise ValueError(f"{self.filename}: duplicated argument '{kw.arg}' in {func_name}()")
            if kw.arg not in _VALID_KWARGS:
                raise ValueError(f"{self.filename}: unknown argument '{kw.arg}' in {func_name}()")
            if kw.arg in ("labels", "hardware", "cluster_backends"):
                parsed[kw.arg] = _extract_list_constant(
                    kw.value, context=f"{self.filename}: {kw.arg} in {func_name}()"
                )
            else:
                v = _extract_constant(kw.value)
                if v is _UNSET:
                    raise ValueError(f"{self.filename}: {kw.arg} in {func_name}() must be a literal constant")
                parsed[kw.arg] = v

        if "est_time" not in parsed:
            raise ValueError(f"{self.filename}: est_time is required in {func_name}()")
        if "suite" not in parsed:
            raise ValueError(f"{self.filename}: suite is required in {func_name}()")

        if not isinstance(parsed["est_time"], (int, float)):
            raise ValueError(f"{self.filename}: est_time must be a number in {func_name}()")
        if not isinstance(parsed["suite"], str):
            raise ValueError(f"{self.filename}: suite must be a string in {func_name}()")

        labels = parsed.get("labels", [])
        if not isinstance(labels, list):
            raise ValueError(f"{self.filename}: labels must be a list or None in {func_name}()")
        backend = _REGISTER_BACKEND_MAP[func_name]
        slow_cpu = backend == HWBackend.CPU and parsed["est_time"] > CPU_FAST_EST_TIME_LIMIT_S
        if slow_cpu and parsed["suite"] != "stage-b-cpu":
            raise ValueError(
                f"{self.filename}: CPU est_time > {CPU_FAST_EST_TIME_LIMIT_S} seconds requires suite='stage-b-cpu'"
            )
        domain_labels = [label for label in labels if label != PERF_LABEL]
        if (backend != HWBackend.CPU or slow_cpu) and not domain_labels:
            raise ValueError(f"{self.filename}: labels in {func_name}() must contain at least one domain label")

        cadence = parsed.get("cadence", REGULAR_CADENCE)
        if cadence not in TEST_CADENCES:
            raise ValueError(f"{self.filename}: cadence must be one of {sorted(TEST_CADENCES)} in {func_name}()")
        if "nightly" in parsed:
            if not isinstance(parsed["nightly"], bool):
                raise ValueError(f"{self.filename}: nightly must be a boolean in {func_name}()")
            if "cadence" in parsed:
                raise ValueError(f"{self.filename}: pass cadence without nightly in {func_name}()")
            cadence = NIGHTLY_CADENCE if parsed["nightly"] else REGULAR_CADENCE

        disabled = parsed.get("disabled", None)
        if disabled is not None and not isinstance(disabled, str):
            raise ValueError(f"{self.filename}: disabled must be a string or None in {func_name}()")

        hardware = parsed.get("hardware", [])
        if backend is HWBackend.CUDA:
            self._check_cuda_hardware(func_name, parsed["suite"], hardware)
        elif hardware:
            raise ValueError(
                f"{self.filename}: hardware in {func_name}() is CUDA-only; "
                f"CPU has no GPU generation and ROCm is a separate backend"
            )

        num_gpus = parsed.get("num_gpus")
        if "num_gpus" in parsed:
            if backend is not HWBackend.CUDA:
                raise ValueError(f"{self.filename}: num_gpus is CUDA-only")
            if type(num_gpus) is not int or not 1 <= num_gpus <= 8:
                raise ValueError(f"{self.filename}: num_gpus must be an integer from 1 to 8")
            if num_gpus > CUDA_STAGES[parsed["suite"]].num_gpus:
                raise ValueError(f"{self.filename}: num_gpus exceeds the home suite's capacity")

        cluster_backends = CLUSTER_BACKENDS
        if "cluster_backends" in parsed:
            if backend is not HWBackend.CUDA:
                raise ValueError(f"{self.filename}: cluster_backends is CUDA-only")
            cluster_backends = self._check_cluster_backends(func_name, parsed["suite"], parsed["cluster_backends"])

        unknown = [label for label in domain_labels if label not in self.known_labels]
        if unknown:
            valid_list = ", ".join(sorted(self.known_labels))
            raise ValueError(
                f"{self.filename}: unknown labels {unknown} in {func_name}(); "
                f"valid labels: [{valid_list}]. "
                f"To add a new label: edit tests/ci/labels.py + create matching "
                f"`run-ci-<label>` in GitHub repo Settings -> Labels."
            )

        return CIRegistry(
            backend=backend,
            filename=self.filename,
            est_time=float(parsed["est_time"]),
            suite=parsed["suite"],
            labels=list(labels),
            hardware=list(hardware),
            cadence=cadence,
            disabled=disabled,
            implicit=False,
            num_gpus=num_gpus,
            cluster_backends=cluster_backends,
        )

    def _check_cluster_backends(self, func_name: str, suite: str, cluster_backends: list) -> tuple[str, ...]:
        """A declared subset of the backends, at least one of which the home stage can run."""
        unknown = [name for name in cluster_backends if name not in CLUSTER_BACKENDS]
        if not cluster_backends or unknown or len(set(cluster_backends)) != len(cluster_backends):
            raise ValueError(
                f"{self.filename}: cluster_backends in {func_name}() must list distinct backends "
                f"from {list(CLUSTER_BACKENDS)} (got {cluster_backends})"
            )
        if not set(cluster_backends) & set(CUDA_STAGES[suite].cluster_backends):
            raise ValueError(
                f"{self.filename}: suite {suite!r} runs only {list(CUDA_STAGES[suite].cluster_backends)}, "
                f"none of cluster_backends={cluster_backends}"
            )
        return tuple(name for name in CLUSTER_BACKENDS if name in cluster_backends)

    def _check_cuda_hardware(self, func_name: str, suite: str, hardware: list) -> None:
        """Validate `hardware` and tie it to the declared home stage.

        The home stage must sit on the test's first supported arch, so "where
        this test lives" and "where it runs by default" cannot disagree.
        """
        if not hardware:
            raise ValueError(
                f"{self.filename}: hardware in {func_name}() must list at least one arch " f"from {list(KNOWN_ARCHES)}"
            )
        unknown = [arch for arch in hardware if arch not in KNOWN_ARCHES]
        if unknown:
            raise ValueError(
                f"{self.filename}: unknown arches {unknown} in {func_name}(); " f"valid arches: {list(KNOWN_ARCHES)}"
            )
        if len(set(hardware)) != len(hardware):
            raise ValueError(f"{self.filename}: duplicated arch in {func_name}() hardware={hardware}")
        if suite not in CUDA_STAGES:
            raise ValueError(
                f"{self.filename}: unknown CUDA suite {suite!r} in {func_name}(); "
                f"valid suites: {sorted(CUDA_STAGES)}"
            )
        home_arch, first = CUDA_STAGES[suite].arch, auto_arch(hardware)
        if home_arch != first:
            raise ValueError(
                f"{self.filename}: suite {suite!r} is {home_arch} but hardware={hardware} "
                f"runs on {first} by default; a test's home stage must be on its first "
                f"supported arch"
            )

    def _collect_ci_registry(self, func_call: ast.Call):
        if not isinstance(func_call.func, ast.Name):
            return None
        if func_call.func.id not in _REGISTER_NAMES:
            return None
        return self._parse_call_args(func_call, func_call.func.id)

    def visit_Module(self, node):
        for stmt in node.body:
            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                continue
            cr = self._collect_ci_registry(stmt.value)
            if cr is not None:
                self.registries.append(cr)


def ut_parse_one_file(filename: str, *, known_labels=KNOWN_LABELS) -> list[CIRegistry]:
    with open(filename) as f:
        file_content = f.read()
    tree = ast.parse(file_content, filename=filename)
    visitor = RegistryVisitor(filename=filename, known_labels=known_labels)
    visitor.visit(tree)
    return visitor.registries


def _is_implicit_fast_cpu_path(filename: str) -> bool:
    return filename.startswith("tests/fast/")


# Directories the CI runner scans.
# 1. tests/fast/ is CPU-only and auto-registers
# 2. the rest require an explicit register_*_ci on each discovered file.
# 3. Only test_*.py are collected.
# 4. Patterns are repo-relative, so the runner must run from the repo root (the same cwd ut_parse_one_file's open() assumes).
_DISCOVERY_ROOTS = ("tests/fast", "tests/fast-gpu", "tests/e2e", "tests/ci")


def discover_ci_files() -> list[str]:
    """Return every CI test file (sorted, repo-relative) across the roots."""
    files: list[str] = []
    for root in _DISCOVERY_ROOTS:
        files.extend(glob.glob(f"{root}/**/test_*.py", recursive=True))
    return sorted(files)


def _file_text_mentions_register(filename: str) -> bool:
    """True when the file's text contains `register_cpu_ci` or
    `register_cuda_ci` as a substring anywhere.

    Used as a defense-in-depth check before synthesizing an implicit CPU
    registry for a tests/fast/ file with zero parsed registries: if the
    file mentions either symbol but the AST visitor found no top-level
    Expr(Call), the file probably has an aliased import, a non-toplevel
    call, or an attribute-style call (`ci_register.register_cpu_ci(...)`)
    -- silently treating it as unregistered would mask the intent.
    """
    try:
        with open(filename) as f:
            content = f.read()
    except OSError:
        return False
    return "register_cpu_ci" in content or "register_cuda_ci" in content


def _make_implicit_cpu_registry(filename: str) -> CIRegistry:
    return CIRegistry(
        backend=HWBackend.CPU,
        filename=filename,
        est_time=1.0,
        suite="stage-a-cpu",
        labels=[],
        cadence=REGULAR_CADENCE,
        disabled=None,
        implicit=True,
    )


def collect_tests(files: list[str], sanity_check: bool = True, *, known_labels=KNOWN_LABELS) -> list[CIRegistry]:
    ci_tests: list[CIRegistry] = []
    for file in files:
        registries = ut_parse_one_file(file, known_labels=known_labels)
        if _is_implicit_fast_cpu_path(file):
            # tests/fast/ is CPU-only by location;
            for r in registries:
                if r.backend != HWBackend.CPU:
                    raise ValueError(
                        f"{file}: register_cuda_ci is forbidden in tests/fast/; "
                        f"move the file to tests/fast-gpu/ instead"
                    )
            if len(registries) == 0:
                if _file_text_mentions_register(file):
                    raise ValueError(
                        f"{file}: file mentions register_cpu_ci or register_cuda_ci "
                        f"textually but no top-level call was parsed; check for "
                        f"aliased import, non-toplevel call, or attribute access"
                    )
                ci_tests.append(_make_implicit_cpu_registry(file))
                continue
        if len(registries) == 0:
            msg = f"No CI registry found in {file}"
            if sanity_check:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)
            continue
        ci_tests.extend(registries)
    return ci_tests
