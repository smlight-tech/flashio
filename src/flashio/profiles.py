# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Pluggable silicon profile registry backed by ``wirespec.SiliconProfile``."""

from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import entry_points

from wirespec import SiliconProfile

__all__ = [
    "PROFILE_ENTRY_POINT_GROUP",
    "ProfileRegistry",
]

PROFILE_ENTRY_POINT_GROUP = "flashio.profiles"


class ProfileRegistry:
    """Registry for built-in and externally contributed :class:`wirespec.SiliconProfile` specs."""

    def __init__(self) -> None:
        self._profiles: dict[str, SiliconProfile] = {}

    def register(
        self,
        profile: SiliconProfile,
        *,
        name: str | None = None,
        replace: bool = False,
    ) -> None:
        key = profile.name if name is None else name
        if not key:
            raise ValueError("Profile name must be non-empty")
        if not replace and key in self._profiles:
            raise ValueError(f"Profile {key!r} is already registered")
        self._profiles[key] = profile

    def get(self, name: str) -> SiliconProfile:
        try:
            return self._profiles[name]
        except KeyError as err:
            raise KeyError(f"Unknown silicon profile {name!r}") from err

    def names(self) -> tuple[str, ...]:
        return tuple(self._profiles)

    def __contains__(self, name: str) -> bool:
        return name in self._profiles

    def __iter__(self) -> Iterator[SiliconProfile]:
        return iter(self._profiles.values())

    def load_entry_points(
        self,
        *,
        group: str = PROFILE_ENTRY_POINT_GROUP,
        replace: bool = False,
    ) -> int:
        """Discover and register silicon profiles via ``importlib.metadata`` entry points."""
        loaded = 0
        for ep in entry_points(group=group):
            obj = ep.load()
            profile: SiliconProfile = obj() if callable(obj) else obj
            self.register(profile, name=ep.name, replace=replace)
            loaded += 1
        return loaded
