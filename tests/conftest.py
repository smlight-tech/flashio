# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Shared deterministic test harnesses for TCP loopback, POSIX PTYs, and failing transports."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Buffer, Callable, Iterator

from flashio.transport.memory import MemoryTransport


@contextlib.asynccontextmanager
async def tcp_server(
    handler: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
) -> AsyncIterator[int]:
    """Start an ephemeral localhost TCP server on ``127.0.0.1:0`` and guarantee clean shutdown."""
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    try:
        sock = server.sockets[0]
        port: int = sock.getsockname()[1]
        yield port
    finally:
        server.close()
        await server.wait_closed()


if sys.platform == "win32":

    def pty_pair() -> contextlib.AbstractContextManager[tuple[int, str]]:
        """Open a raw POSIX PTY pair (unsupported on Windows)."""
        raise RuntimeError("pty_pair() is only supported on POSIX platforms")

else:

    @contextlib.contextmanager
    def pty_pair() -> Iterator[tuple[int, str]]:
        """Open a raw POSIX PTY pair and yield ``(master_fd, slave_path)`` with guaranteed cleanup."""
        import tty

        master_fd, slave_fd = os.openpty()
        slave_path = os.ttyname(slave_fd)
        tty.setraw(master_fd)
        tty.setraw(slave_fd)
        try:
            yield master_fd, slave_path
        finally:
            with contextlib.suppress(OSError):
                os.close(master_fd)
            with contextlib.suppress(OSError):
                os.close(slave_fd)


class FailingMemoryTransport(MemoryTransport):
    """MemoryTransport subclass injecting an error on matching ``write()`` calls."""

    def __init__(
        self,
        exc: Exception,
        *,
        predicate: Callable[[bytes], bool] | None = None,
        on_write: Callable[[bytes], bytes | None] | None = None,
    ) -> None:
        super().__init__(on_write=on_write)
        self._exc = exc
        self._predicate = predicate

    async def write(self, data: Buffer) -> None:
        raw = bytes(memoryview(data).cast("B"))
        if self._predicate is None or self._predicate(raw):
            raise self._exc
        await super().write(data)
