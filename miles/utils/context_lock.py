import asyncio
import contextlib
import contextvars
import functools
import inspect
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from types import TracebackType
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

WAIT_LOG_INTERVAL_SECONDS: float = 5.0
LOCK_ATTRIBUTE_NAME: str = "context_lock"

_DISCIPLINE_MARKER_ATTRIBUTE_NAME: str = "_context_lock_discipline"
_DISCIPLINE_ENFORCED_ATTRIBUTE_NAME: str = "_context_lock_discipline_enforced"
_DISCIPLINE_OWNER_ATTRIBUTE_NAME: str = "_context_lock_discipline_owner"

# the annotation machinery (PEP 649) plants these in the class dict; they are not methods of the class
_ANNOTATION_MEMBER_NAMES: frozenset[str] = frozenset({"__annotate__", "__annotate_func__"})


class _LockGrant(NamedTuple):
    lock: "ContextLock"
    generation: int


_held_lock: contextvars.ContextVar["_LockGrant | None"] = contextvars.ContextVar("held_context_lock", default=None)


class ContextLock:
    def __init__(self, name: str) -> None:
        self._name = name
        self._lock = asyncio.Lock()
        self._generation_counter: int = 0
        self._active_generation: int | None = None
        self._detached = False
        self._detach_disabled = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def locked(self) -> bool:
        return self._lock.locked()

    @property
    def held_in_current_context(self) -> bool:
        if self._active_generation is None:
            return False
        grant = _held_lock.get()
        return grant is not None and grant.lock is self and grant.generation == self._active_generation

    async def __aenter__(self) -> "ContextLock":
        await self.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.release()
        else:
            self._release_if_held()

    async def acquire(self) -> None:
        self._assert_no_live_grant("acquire")
        wait_reminder = asyncio.ensure_future(self._remind_while_waiting())
        try:
            await self._lock.acquire()
        finally:
            wait_reminder.cancel()
        _held_lock.set(_LockGrant(lock=self, generation=self._issue_generation()))

    def release(self) -> None:
        self._assert_held_in_current_context()
        self._active_generation = None
        _held_lock.set(None)
        self._lock.release()

    def _release_if_held(self) -> None:
        if self.held_in_current_context:
            self.release()
        else:
            logger.error(f"Lock {self._name!r} is not held by the current context on exception exit; skipping release")

    @contextlib.asynccontextmanager
    async def with_released(self) -> AsyncIterator[None]:
        self.release()
        try:
            yield
        finally:
            await self.acquire()

    def detach(self) -> None:
        self._assert_held_in_current_context()
        if self._detach_disabled:
            self.release()
            return
        self._detached = True
        self._active_generation = None
        _held_lock.set(None)

    def reattach(self) -> None:
        assert self._detached, f"Cannot reattach lock {self._name!r}: it was not detached"
        assert self._lock.locked(), f"Cannot reattach lock {self._name!r}: it is no longer locked"
        self._assert_no_live_grant("reattach")
        self._detached = False
        _held_lock.set(_LockGrant(lock=self, generation=self._issue_generation()))

    def release_if_detached(self) -> None:
        if self._detached:
            self.reattach()
            self.release()

    @contextlib.contextmanager
    def detach_disabled(self) -> Iterator[None]:
        # For a caller that leaves no call to reattach: a detached lock is released, now and at each detach inside.
        self._detach_disabled = True
        try:
            self.release_if_detached()
            yield
        finally:
            self._detach_disabled = False

    def _issue_generation(self) -> int:
        self._generation_counter += 1
        self._active_generation = self._generation_counter
        return self._generation_counter

    def _assert_no_live_grant(self, action: str) -> None:
        grant = _held_lock.get()
        assert (
            grant is None or not grant.lock.held_in_current_context
        ), f"Cannot {action} lock {self._name!r}: a context lock is already held"

    def _assert_held_in_current_context(self) -> None:
        assert self.held_in_current_context, f"Lock {self._name!r} must be held by the current context"

    async def _remind_while_waiting(self) -> None:
        wait_start_time = time.monotonic()
        while True:
            await asyncio.sleep(WAIT_LOG_INTERVAL_SECONDS)
            logger.info(f"Still waiting for lock {self._name!r} after {time.monotonic() - wait_start_time:.0f}s")


def enforce_lock_discipline(cls: type) -> type:
    for member_name, member in vars(cls).items():
        if member_name in _ANNOTATION_MEMBER_NAMES:
            continue
        for fn in _extract_checkable_functions(member):
            assert (
                getattr(fn, _DISCIPLINE_MARKER_ATTRIBUTE_NAME, None) is not None
            ), (  # config-access-exempt: attribute selected at runtime from _DISCIPLINE_MARKER_ATTRIBUTE_NAME
                f"{cls.__name__}.{member_name} must be decorated with one of the context-lock decorators "
                f"(e.g. with_lock or lock_exempt)"
            )
            _propagate_discipline_owner(fn=fn, owner=cls)
    setattr(cls, _DISCIPLINE_ENFORCED_ATTRIBUTE_NAME, True)
    return cls


def with_lock(fn: Callable[..., Any]) -> Callable[..., Any]:
    assert inspect.iscoroutinefunction(fn), f"{fn.__qualname__} must be async to use with_lock"

    @functools.wraps(fn)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        _assert_owner_enforces_discipline(wrapper, self)
        async with _get_lock(self):
            return await fn(self, *args, **kwargs)

    return _mark(wrapper, "with_lock")


def acquires_lock(fn: Callable[..., Any]) -> Callable[..., Any]:
    assert inspect.iscoroutinefunction(fn), f"{fn.__qualname__} must be async to use acquires_lock"

    @functools.wraps(fn)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        _assert_owner_enforces_discipline(wrapper, self)
        lock = _get_lock(self)
        await lock.acquire()
        try:
            result = await fn(self, *args, **kwargs)
        except BaseException:
            lock._release_if_held()
            raise
        lock.detach()
        return result

    return _mark(wrapper, "acquires_lock")


def releases_lock(fn: Callable[..., Any]) -> Callable[..., Any]:
    assert inspect.iscoroutinefunction(fn), f"{fn.__qualname__} must be async to use releases_lock"

    @functools.wraps(fn)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        _assert_owner_enforces_discipline(wrapper, self)
        lock = _get_lock(self)
        lock.reattach()
        try:
            return await fn(self, *args, **kwargs)
        finally:
            lock.release()

    return _mark(wrapper, "releases_lock")


def requires_lock(fn: Callable[..., Any]) -> Callable[..., Any]:
    def assert_precondition(self: Any) -> None:
        _assert_owner_enforces_discipline(wrapper, self)
        _assert_own_lock_held(fn, self)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            assert_precondition(self)
            return await fn(self, *args, **kwargs)

    else:

        @functools.wraps(fn)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            assert_precondition(self)
            return fn(self, *args, **kwargs)

    return _mark(wrapper, "requires_lock")


def lock_exempt(fn: Callable[..., Any]) -> Callable[..., Any]:
    return _mark(fn, "lock_exempt")


def _extract_checkable_functions(member: Any) -> list[Callable[..., Any]]:
    if isinstance(member, (staticmethod, classmethod)):
        return [member.__func__]
    if isinstance(member, property):
        return [accessor for accessor in (member.fget, member.fset, member.fdel) if accessor is not None]
    if inspect.isfunction(member):
        return [member]
    return []


def _propagate_discipline_owner(fn: Callable[..., Any], owner: type) -> None:
    target: Any = fn
    seen: set[int] = set()
    while target is not None and id(target) not in seen:
        seen.add(id(target))
        function = target.__func__ if inspect.ismethod(target) else target
        if inspect.isfunction(function):
            owners = getattr(
                function, _DISCIPLINE_OWNER_ATTRIBUTE_NAME, None
            )  # config-access-exempt: attribute selected at runtime from _DISCIPLINE_OWNER_ATTRIBUTE_NAME
            if owners is None:
                setattr(function, _DISCIPLINE_OWNER_ATTRIBUTE_NAME, {owner})
            else:
                owners.add(owner)
        target = getattr(
            target, "__wrapped__", None
        )  # config-access-exempt: inspect optional decorator metadata and wrapper links


def _get_lock(obj: Any) -> ContextLock:
    lock = getattr(
        obj, LOCK_ATTRIBUTE_NAME
    )  # config-access-exempt: attribute selected at runtime from LOCK_ATTRIBUTE_NAME
    assert isinstance(lock, ContextLock), f"{type(obj).__name__}.{LOCK_ATTRIBUTE_NAME} must be a ContextLock"
    return lock


def _mark(fn: Callable[..., Any], discipline: str) -> Callable[..., Any]:
    setattr(fn, _DISCIPLINE_MARKER_ATTRIBUTE_NAME, discipline)
    return fn


def _assert_own_lock_held(fn: Callable[..., Any], obj: Any) -> None:
    lock = _get_lock(obj)
    assert (
        lock.held_in_current_context
    ), f"{fn.__qualname__} must be called with the {lock.name!r} context lock held by the current context"


def _assert_owner_enforces_discipline(wrapper: Callable[..., Any], obj: Any) -> None:
    owners = getattr(
        wrapper, _DISCIPLINE_OWNER_ATTRIBUTE_NAME, None
    )  # config-access-exempt: attribute selected at runtime from _DISCIPLINE_OWNER_ATTRIBUTE_NAME
    assert owners is not None, (
        f"{wrapper.__qualname__} uses a context-lock decorator, but its class is not decorated "
        f"with @enforce_lock_discipline"
    )
    assert any(_receiver_belongs_to(obj, owner) for owner in owners), (
        f"{wrapper.__qualname__} is guarded on behalf of {sorted(owner.__name__ for owner in owners)}, "
        f"but was called on a {type(obj).__name__}"
    )


def _receiver_belongs_to(obj: Any, owner: type) -> bool:
    if isinstance(obj, type):
        return issubclass(obj, owner)
    return isinstance(obj, owner)
