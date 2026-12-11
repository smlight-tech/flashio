# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Hardware and callback reset strategy protocol and core implementations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol, runtime_checkable

from flashio.errors import BootloaderEntryError
from flashio.transport.base import ByteTransport

__all__ = [
    "CallbackResetStrategy",
    "NoopResetStrategy",
    "ResetStrategy",
]


@runtime_checkable
class ResetStrategy(Protocol):
    """Strategy for placing a target device into its bootloader."""

    @property
    def name(self) -> str: ...

    async def invoke(self, transport: ByteTransport) -> None:
        """Invoke bootloader entry on the target."""


class NoopResetStrategy:
    """No-op reset strategy when the target is already in bootloader mode."""

    name: str = "noop"

    async def invoke(self, transport: ByteTransport) -> None:
        return None


class CallbackResetStrategy:
    """Delegate bootloader entry to a caller-supplied async hook.

    Used for out-of-band network/HTTP/RPC triggers (such as coordinator web APIs
    or lab harness relays) without coupling ``flashio`` to vendor HTTP clients.
    """

    def __init__(
        self,
        callback: Callable[[ByteTransport], Awaitable[None]],
        *,
        name: str = "callback",
    ) -> None:
        self.name = name
        self._callback = callback

    async def invoke(self, transport: ByteTransport) -> None:
        try:
            await self._callback(transport)
        except BootloaderEntryError:
            raise
        except Exception as err:
            raise BootloaderEntryError(f"Reset hook {self.name!r} failed: {err}") from err
