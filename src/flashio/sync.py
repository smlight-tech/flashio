# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Thin synchronous facade over :class:`~flashio.session.FlashSession`."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence

from wirespec import SiliconProfile

from flashio.backends.base import BackendRegistry, EraseMode
from flashio.events import FlashResult, ProgressCallback
from flashio.firmware import FirmwareImage
from flashio.probes.base import ProbeRegistry
from flashio.profiles import ProfileRegistry
from flashio.reset.base import ResetStrategy
from flashio.session import EntryMode, FlashSession
from flashio.transport import transport_from_url
from flashio.transport.base import ByteTransport

__all__ = [
    "flash_sync",
]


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
