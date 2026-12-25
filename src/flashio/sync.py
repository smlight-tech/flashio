# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Synchronous facades over :class:`~flashio.session.FlashSession`."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Coroutine, Sequence
from types import TracebackType
from typing import Any, Self, TypeVar

from wirespec import SiliconProfile

from flashio.backends.base import BackendRegistry, EraseMode
from flashio.errors import FlasherError, TransportError
from flashio.events import AppInfo, FlashResult, ProgressCallback
from flashio.firmware import FirmwareImage
from flashio.probes.base import ProbeRegistry
from flashio.profiles import ProfileRegistry
from flashio.reset.base import ResetStrategy
from flashio.session import EntryMode, FlashSession
from flashio.transport import transport_from_url
from flashio.transport.base import ByteTransport

__all__ = [
    "SyncSession",
    "flash_sync",
]

_T = TypeVar("_T")
_LOGGER = logging.getLogger("flashio.sync")


class SyncSession:
    """Persistent synchronous facade over a transport and :class:`~flashio.session.FlashSession`.

    Runs a dedicated background asyncio event-loop thread so interactive multi-step operations
    (connect, inspect, read, write, verify, reset) stay bound to one event loop and can be
    driven safely from any synchronous or GUI worker thread.
    """

    def __init__(
        self,
        transport: ByteTransport | str | os.PathLike[str],
        *,
        reset: ResetStrategy | Sequence[ResetStrategy] | None = None,
        probes: ProbeRegistry | None = None,
        backends: BackendRegistry | None = None,
        profiles: ProfileRegistry | None = None,
        baudrate: int = 115200,
        rtscts: bool = False,
        xonxoff: bool = False,
        initial_dtr: bool | None = None,
        initial_rts: bool | None = None,
        connect_timeout: float = 5.0,
        thread_name: str = "flashio-sync",
    ) -> None:
        self.transport: ByteTransport = (
            transport_from_url(
                transport,
                baudrate=baudrate,
                rtscts=rtscts,
                xonxoff=xonxoff,
                initial_dtr=initial_dtr,
                initial_rts=initial_rts,
                connect_timeout=connect_timeout,
            )
            if isinstance(transport, (str, os.PathLike))
            else transport
        )
        self.session = FlashSession(
            self.transport,
            reset=reset,
            probes=probes,
            backends=backends,
            profiles=profiles,
        )
        self._thread_name = thread_name
        self._lock = threading.Lock()
        self._open_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._opened = False
        self._closed = False

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._opened and self._loop is not None and not self._closed

    def _run_loop(self, loop: asyncio.AbstractEventLoop, ready: threading.Event) -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)

        try:
            loop.run_forever()
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    def open(self) -> Self:
        """Start the background event loop and open the underlying transport."""
        with self._open_lock:
            with self._lock:
                if self._closed:
                    raise TransportError("SyncSession is closed")
                if self._opened and self._loop is not None:
                    return self

                loop = asyncio.new_event_loop()
                ready = threading.Event()
                thread = threading.Thread(
                    target=self._run_loop,
                    args=(loop, ready),
                    name=self._thread_name,
                    daemon=True,
                )
                thread.start()
                ready.wait()

                self._loop = loop
                self._thread = thread

            try:
                asyncio.run_coroutine_threadsafe(self.transport.open(), loop).result()
            except BaseException:
                self.close()
                raise

            with self._lock:
                if self._closed:
                    raise TransportError("SyncSession is closed")
                self._opened = True

        return self

    def run(self, coro: Coroutine[Any, Any, _T]) -> _T:
        """Execute *coro* on the session's background event loop and return its result."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        with self._lock:
            if not self._opened or self._loop is None or self._closed:
                coro.close()
                raise TransportError("SyncSession is not open")
            if running_loop is self._loop:
                coro.close()
                raise RuntimeError("SyncSession.run() cannot be called from its own event-loop thread")
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)

        return future.result()

    def probe_application(
        self,
        *,
        probe_names: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> AppInfo | None:
        """Synchronously probe the target using :meth:`FlashSession.probe_application`."""
        return self.run(self.session.probe_application(probe_names=probe_names, timeout=timeout))

    def flash(
        self,
        image: FirmwareImage | str | os.PathLike[str],
        *,
        backend: str,
        entry_mode: EntryMode = "auto",
        probe_names: Sequence[str] | None = None,
        profile: SiliconProfile | str | None = None,
        erase: EraseMode = "full",
        force: bool = False,
        verify: bool = True,
        reset_after: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> FlashResult:
        """Synchronously run :meth:`FlashSession.flash` on the open transport."""
        resolved_image = image if isinstance(image, FirmwareImage) else FirmwareImage.from_file(image)
        return self.run(
            self.session.flash(
                resolved_image,
                backend=backend,
                entry_mode=entry_mode,
                probe_names=probe_names,
                profile=profile,
                erase=erase,
                force=force,
                verify=verify,
                reset_after=reset_after,
                on_progress=on_progress,
            )
        )

    def close(self) -> None:
        """Close the transport and shut down the background event-loop thread."""
        with self._lock:
            if self._closed:
                return
            self._opened = False
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

        if loop is None:
            return

        async def _close_transport_and_stop() -> None:
            try:
                await self.transport.close()
            except (FlasherError, OSError) as err:
                _LOGGER.debug("Ignoring cleanup error closing transport: %s", err)
            finally:
                loop.stop()

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            task = loop.create_task(_close_transport_and_stop())
            self._close_task = task
            task.add_done_callback(lambda _t: setattr(self, "_close_task", None))
            return

        try:
            try:
                asyncio.run_coroutine_threadsafe(self.transport.close(), loop).result()
            except (FlasherError, OSError) as err:
                _LOGGER.debug("Ignoring cleanup error closing transport: %s", err)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread is not threading.current_thread():
                thread.join()

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def flash_sync(
    transport: ByteTransport | str | os.PathLike[str],
    image: FirmwareImage | str | os.PathLike[str],
    *,
    backend: str,
    reset: ResetStrategy | Sequence[ResetStrategy] | None = None,
    probes: ProbeRegistry | None = None,
    backends: BackendRegistry | None = None,
    profiles: ProfileRegistry | None = None,
    entry_mode: EntryMode = "auto",
    probe_names: Sequence[str] | None = None,
    profile: SiliconProfile | str | None = None,
    erase: EraseMode = "full",
    force: bool = False,
    verify: bool = True,
    reset_after: bool = True,
    on_progress: ProgressCallback | None = None,
    baudrate: int = 115200,
    rtscts: bool = False,
    xonxoff: bool = False,
    initial_dtr: bool | None = None,
    initial_rts: bool | None = None,
    connect_timeout: float = 5.0,
) -> FlashResult:
    """Synchronously open *transport*, run :meth:`FlashSession.flash`, and close *transport*.

    Must not be called from inside an active asyncio event loop (call ``await FlashSession.flash()``
    directly or offload ``flash_sync()`` via ``asyncio.to_thread()``).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "flash_sync() cannot be called from an active asyncio event loop; "
            "await FlashSession.flash() directly or run flash_sync() via asyncio.to_thread()"
        )

    resolved_image = image if isinstance(image, FirmwareImage) else FirmwareImage.from_file(image)
    resolved_transport: ByteTransport = (
        transport_from_url(
            transport,
            baudrate=baudrate,
            rtscts=rtscts,
            xonxoff=xonxoff,
            initial_dtr=initial_dtr,
            initial_rts=initial_rts,
            connect_timeout=connect_timeout,
        )
        if isinstance(transport, (str, os.PathLike))
        else transport
    )

    async def _run() -> FlashResult:
        async with resolved_transport:
            session = FlashSession(
                resolved_transport,
                reset=reset,
                probes=probes,
                backends=backends,
                profiles=profiles,
            )
            return await session.flash(
                resolved_image,
                backend=backend,
                entry_mode=entry_mode,
                probe_names=probe_names,
                profile=profile,
                erase=erase,
                force=force,
                verify=verify,
                reset_after=reset_after,
                on_progress=on_progress,
            )

    return asyncio.run(_run())
