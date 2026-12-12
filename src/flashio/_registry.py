# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Shared generic registry base for backends, probes, and silicon profiles."""

from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import entry_points
from typing import Protocol, cast

__all__ = ["_NamedItem", "_Registry"]


class _NamedItem(Protocol):
    @property
    def name(self) -> str: ...


class _Registry[T: _NamedItem]:
    """Generic named plugin registry with uniform entry-point discovery."""

    _kind: str = "Item"
    _default_group: str = ""
    _protocol: type[object] = object

    def __init__(self) -> None:
        self._items: dict[str, T] = {}

    def register(self, item: T, *, name: str | None = None, replace: bool = False) -> None:
        if not isinstance(item, self._protocol):
            raise TypeError(f"{self._kind} {item!r} does not conform to {self._protocol.__name__}")
        key = item.name if name is None else name
        if not key:
            raise ValueError(f"{self._kind} name must be non-empty")
        if not replace and key in self._items:
            raise ValueError(f"{self._kind} {key!r} is already registered")
        self._items[key] = item

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as err:
            raise KeyError(f"Unknown {self._kind.lower()} {name!r}") from err

    def names(self) -> tuple[str, ...]:
        return tuple(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[T]:
        return iter(self._items.values())

    def load_entry_points(
        self,
        *,
        group: str | None = None,
        replace: bool = False,
    ) -> int:
        """Discover and register plugins advertised via ``importlib.metadata`` entry points."""
        target_group = self._default_group if group is None else group
        loaded = 0
        for ep in entry_points(group=target_group):
            obj = ep.load()
            candidate: object = obj() if callable(obj) else obj
            if not isinstance(candidate, self._protocol):
                raise TypeError(
                    f"Entry point {ep.name!r} in group {target_group!r} returned {candidate!r}, "
                    f"which does not conform to {self._protocol.__name__}"
                )
            self.register(cast(T, candidate), name=ep.name, replace=replace)
            loaded += 1
        return loaded
