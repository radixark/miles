# doc-dev: docs/developer/reconcile-loop.md
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from miles.utils.workers.reconcile.source_event import (
    DeleteEvent,
    ObjectKey,
    ParentKey,
    ReplaceEvent,
    SourceEvent,
    UpsertEvent,
)

logger = logging.getLogger(__name__)

KeyMapFn = Callable[[Any], frozenset[ParentKey]]


@dataclass(frozen=True)
class _CachedObject:
    obj: Any
    parents: frozenset[ParentKey]


class ObjectStore:
    def __init__(self, *, key_map: KeyMapFn | None) -> None:
        self._key_map = key_map
        self._cache: dict[ObjectKey, _CachedObject] = {}

    def get_by_parent(self, parent_key: ParentKey) -> list[Any]:
        return [self._cache[key].obj for key in sorted(self._cache) if parent_key in self._cache[key].parents]

    def parent_keys(self) -> set[ParentKey]:
        return {parent for entry in self._cache.values() for parent in entry.parents}

    def __contains__(self, key: ObjectKey) -> bool:
        return key in self._cache

    def handle_event(self, event: SourceEvent) -> set[ParentKey]:
        match event:
            case ReplaceEvent():
                return self._handle_replace(event)
            case UpsertEvent():
                return self._handle_upsert(event)
            case DeleteEvent():
                return self._handle_delete(event)
            case _:
                raise AssertionError(f"Unknown source event {event=}")

    def _handle_replace(self, event: ReplaceEvent) -> set[ParentKey]:
        parents = {key: self._parents_of(key=key, obj=obj) for key, obj in event.objects.items()}
        mapped = {key: obj for key, obj in event.objects.items() if parents[key]}

        affected_parents: set[ParentKey] = set()
        for key, obj in mapped.items():
            affected_parents |= self._apply_upsert(key=key, obj=obj, parents=parents[key])
        for key in [key for key in self._cache if key not in mapped]:
            affected_parents |= self._apply_delete(key=key, last_obj=None)
        return affected_parents

    def _handle_upsert(self, event: UpsertEvent) -> set[ParentKey]:
        parents = self._parents_of(key=event.key, obj=event.obj)
        if parents:
            return self._apply_upsert(key=event.key, obj=event.obj, parents=parents)
        if event.key not in self._cache:
            return set()
        return self._apply_delete(key=event.key, last_obj=None)

    def _handle_delete(self, event: DeleteEvent) -> set[ParentKey]:
        return self._apply_delete(key=event.key, last_obj=event.last_obj)

    def _apply_upsert(self, *, key: ObjectKey, obj: Any, parents: frozenset[ParentKey]) -> set[ParentKey]:
        previous = self._cache.get(key)
        self._cache[key] = _CachedObject(obj=obj, parents=parents)
        return set(parents) if previous is None else set(parents | previous.parents)

    def _apply_delete(self, *, key: ObjectKey, last_obj: Any) -> set[ParentKey]:
        removed = self._cache.pop(key, None)
        if removed is not None:
            return set(removed.parents)
        if last_obj is None:
            logger.warning(f"ObjectStore dropping a delete it cannot attribute to a parent {key=}")
            return set()
        return set(self._parents_of(key=key, obj=last_obj))

    def _parents_of(self, *, key: ObjectKey, obj: Any) -> frozenset[ParentKey]:
        if self._key_map is None:
            return frozenset({key})
        try:
            return self._key_map(obj)
        except Exception:
            logger.error(f"ObjectStore dropping an object whose key_map failed {key=}", exc_info=True)
            return frozenset()
