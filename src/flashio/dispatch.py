# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Vendor-agnostic backend/probe dispatch registry and session factory."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Buffer, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from wirespec import FirmwareFormat, SiliconProfile, detect_format
from wirespec.esp import EspChipSpec, EspSpecError, esp_chip_by_name
from wirespec.xmodem import has_gecko_prompt, parse_gecko_banner

from flashio._validation import require_non_negative_float, require_positive_float
from flashio.backends.base import BackendRegistry, BootloaderBackend
from flashio.backends.esp import EspBackend
from flashio.backends.gecko import GeckoBackend
from flashio.backends.sbl import SblBackend
from flashio.errors import ImageError, ImageValidationError, TransportError
from flashio.events import AppInfo, TargetInfo
from flashio.firmware import FirmwareImage
from flashio.probes.base import AppProbe, ProbeRegistry
from flashio.probes.ezsp import EzspProbe
from flashio.probes.gecko import GeckoBootloaderProbe
from flashio.probes.spinel import SpinelProbe
from flashio.probes.zerostack import ZeroStackProbe
from flashio.probes.znp import ZnpProbe
from flashio.profiles import ProfileRegistry
from flashio.reset.base import ResetStrategy
from flashio.session import EntryMode, FlashSession
from flashio.transport import transport_from_url, wire_tap
from flashio.transport.base import ByteTransport, SerialControl
from flashio.transport.tcp import unwrap_tcp_transport

__all__ = [
    "AutoProbeResult",
    "BackendEntry",
    "BackendFactory",
    "ProbeFactory",
    "auto_probe",
    "create_backend",
    "create_session",
    "default_probes_for_backend",
    "get_backend_entry",
    "list_backends",
    "list_probes",
    "open_session",
    "register_backend",
    "register_probe",
    "validate_firmware",
]

_LOGGER = logging.getLogger("flashio.dispatch")
_PASSIVE_READ_CHUNK = 256
_MAX_PASSIVE_BUF_BYTES = 8192
_PROBE_PRIORITY_HIGH_BAUD: tuple[str, ...] = ("zerostack", "spinel", "znp", "gecko_bootloader", "ezsp")
_PROBE_PRIORITY_115200: tuple[str, ...] = ("znp", "gecko_bootloader", "zerostack", "spinel", "ezsp")
_ZEROSTACK_PER_REQ_FACTOR: float = 1.5
_ZEROSTACK_MAX_STEPS: int = 4
_EZSP_RSTACK_MIN_TIMEOUT_S: float = 0.250
_EZSP_MAX_STEPS: int = 4
_DEFAULT_SERIAL_PROBE_TIMEOUT_S: float = 0.050
_DEFAULT_NETWORK_PROBE_TIMEOUT_S: float = 0.500
_NETWORK_URL_SCHEMES: tuple[str, ...] = ("socket://", "tcp://", "rfc2217://")

BackendFactory = Callable[..., BootloaderBackend]
ProbeFactory = Callable[[], AppProbe]


@dataclass(frozen=True, slots=True)
class AutoProbeResult:
    """Result of a non-destructive :func:`auto_probe` scan."""

    backend: str | None
    probe: str
    baudrate: int
    info: AppInfo


@dataclass(frozen=True, slots=True)
class BackendEntry:
    """Registered backend factory, default probes, formats, and capability flags."""

    name: str
    factory: BackendFactory
    default_probes: tuple[str, ...] = ()
    accepted_formats: tuple[FirmwareFormat, ...] = ()
    segment_alignment: int | None = None
    supports_read_memory: bool = False
    default_entry_mode: EntryMode = "auto"
    supports_crash_loop_detection: bool = False
    supports_secondary_ieee: bool = False


_BACKEND_ENTRIES: dict[str, BackendEntry] = {}
_PROBE_FACTORIES: dict[str, ProbeFactory] = {}


def _validate_name(name: str, kind: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} name must be a non-empty string")
    return name


def register_backend(
    name: str,
    factory: BackendFactory,
    *,
    default_probes: Sequence[str] = (),
    accepted_formats: Sequence[FirmwareFormat] = (),
    segment_alignment: int | None = None,
    supports_read_memory: bool = False,
    default_entry_mode: EntryMode = "auto",
    supports_crash_loop_detection: bool = False,
    supports_secondary_ieee: bool = False,
    replace: bool = False,
) -> None:
    """Register a backend factory, default probes, accepted formats, and capabilities."""
    key = _validate_name(name, "Backend")
    if key in _BACKEND_ENTRIES and not replace:
        raise ValueError(f"Backend {key!r} is already registered")
    probe_tuple = tuple(_validate_name(p, "Probe") for p in default_probes)
    _BACKEND_ENTRIES[key] = BackendEntry(
        name=key,
        factory=factory,
        default_probes=probe_tuple,
        accepted_formats=tuple(accepted_formats),
        segment_alignment=segment_alignment,
        supports_read_memory=supports_read_memory,
        default_entry_mode=default_entry_mode,
        supports_crash_loop_detection=supports_crash_loop_detection,
        supports_secondary_ieee=supports_secondary_ieee,
    )


def register_probe(
    name: str,
    factory: ProbeFactory,
    *,
    replace: bool = False,
) -> None:
    """Register an application probe factory."""
    key = _validate_name(name, "Probe")
    if key in _PROBE_FACTORIES and not replace:
        raise ValueError(f"Probe {key!r} is already registered")
    _PROBE_FACTORIES[key] = factory


def get_backend_entry(name: str) -> BackendEntry:
    """Return the registered :class:`BackendEntry` for *name*."""
    try:
        return _BACKEND_ENTRIES[name]
    except KeyError as err:
        available = ", ".join(sorted(_BACKEND_ENTRIES)) or "(none)"
        raise KeyError(f"Unknown backend {name!r}; registered: {available}") from err


def list_backends() -> tuple[str, ...]:
    """Return all registered canonical backend names."""
    return tuple(_BACKEND_ENTRIES)


def list_probes() -> tuple[str, ...]:
    """Return all registered application probe names."""
    return tuple(_PROBE_FACTORIES)


def default_probes_for_backend(backend: str) -> tuple[str, ...]:
    """Return the default application probe names for *backend*."""
    return get_backend_entry(backend).default_probes


def create_backend(backend: str, **backend_kwargs: Any) -> BootloaderBackend:
    """Instantiate a registered backend by canonical name."""
    entry = get_backend_entry(backend)
    return entry.factory(**backend_kwargs)


def _resolve_esp_chip(profile: SiliconProfile | EspChipSpec) -> EspChipSpec:
    try:
        return esp_chip_by_name(profile.name)
    except EspSpecError as err:
        raise ImageValidationError(f"Unsupported ESP profile {profile.name!r}: {err}") from err


def validate_firmware(
    data: Buffer | FirmwareImage,
    *,
    backend: str,
    profile: SiliconProfile | EspChipSpec,
    allow_raw: bool = False,
    require_eof: bool = True,
    base_address: int = 0,
    force: bool = False,
    **backend_kwargs: Any,
) -> FirmwareImage:
    """Parse firmware bytes and validate the image for a backend and silicon profile.

    Raises:
        ImageError: The container is malformed or unsupported by the selected backend.
        ImageValidationError: The image conflicts with the target profile or memory layout.
    """
    entry = get_backend_entry(backend)
    allowed = entry.accepted_formats
    if allow_raw and FirmwareFormat.RAW_BIN not in allowed:
        allowed = (*allowed, FirmwareFormat.RAW_BIN)

    if isinstance(data, FirmwareImage):
        fmt = data.format
        if allowed and fmt not in allowed:
            expected = ", ".join(f.value for f in allowed)
            raise ImageError(f"Unsupported firmware format {fmt.value!r} for backend {backend!r} (expected {expected})")
        if fmt == FirmwareFormat.IHEX:
            if not data.segments():
                raise ImageError(f"Intel HEX firmware for backend {backend!r} contains no data records")
            image = data.aligned(entry.segment_alignment, fill=0xFF) if entry.segment_alignment else data
        else:
            image = data
    else:
        raw = bytes(memoryview(data))
        fmt = detect_format(raw)
        if allowed and fmt not in allowed:
            expected = ", ".join(f.value for f in allowed)
            raise ImageError(f"Unsupported firmware format {fmt.value!r} for backend {backend!r} (expected {expected})")

        if fmt == FirmwareFormat.IHEX:
            parsed = FirmwareImage.from_bytes(raw, format=FirmwareFormat.IHEX, require_eof=require_eof)
            if not parsed.segments():
                raise ImageError(f"Intel HEX firmware for backend {backend!r} contains no data records")
            image = parsed.aligned(entry.segment_alignment, fill=0xFF) if entry.segment_alignment else parsed
        else:
            image = FirmwareImage.from_bytes(raw, format=fmt, base_address=base_address)

    expected_target = TargetInfo(
        backend=backend,
        chip_name=profile.name,
        flash_size=getattr(profile, "flash_size", 0),
        profile=None if backend == "esp" else cast(SiliconProfile, profile),
        metadata=({"chip_id": f"0x{_resolve_esp_chip(profile).image_chip_id:04X}"} if backend == "esp" else {}),
    )
    driver = entry.factory(**backend_kwargs)
    driver.validate(expected_target, image, force=force)

    return image


def _build_probe_registry(
    probe_names: Sequence[str] | None,
    *,
    load_plugins: bool = True,
) -> ProbeRegistry:
    reg = ProbeRegistry()
    if probe_names is None:
        for factory in _PROBE_FACTORIES.values():
            reg.register(factory(), replace=True)
        if load_plugins:
            reg.load_entry_points(replace=True)
        return reg

    # Include entry-point plugins when resolving explicit names not in _PROBE_FACTORIES.
    plugin_reg: ProbeRegistry | None = None
    for name in probe_names:
        probe_factory = _PROBE_FACTORIES.get(name)
        if probe_factory is not None:
            reg.register(probe_factory(), replace=True)
            continue
        if load_plugins:
            if plugin_reg is None:
                plugin_reg = ProbeRegistry()
                plugin_reg.load_entry_points(replace=True)
            if name in plugin_reg:
                reg.register(plugin_reg.get(name), replace=True)
                continue
        available = ", ".join(sorted(_PROBE_FACTORIES)) or "(none)"
        raise KeyError(f"Unknown probe {name!r}; registered: {available}")
    return reg


def _build_backend_registry(
    backend: str | None,
    backend_kwargs: dict[str, Any],
    *,
    load_plugins: bool = True,
) -> BackendRegistry:
    reg = BackendRegistry()
    for name, entry in _BACKEND_ENTRIES.items():
        if name == backend:
            continue
        reg.register(entry.factory(), replace=True)
    if load_plugins:
        reg.load_entry_points(replace=True)

    if backend is not None:
        if backend in _BACKEND_ENTRIES:
            reg.register(_BACKEND_ENTRIES[backend].factory(**backend_kwargs), replace=True)
        elif backend in reg:
            if backend_kwargs:
                raise ValueError(f"Plugin backend {backend!r} does not accept factory kwargs via open_session()")
        else:
            get_backend_entry(backend)
    return reg


def open_session(
    transport: ByteTransport | str | os.PathLike[str],
    *,
    backend: str | None = None,
    reset: ResetStrategy | Sequence[ResetStrategy] | None = None,
    probes: Sequence[str] | None = None,
    profiles: ProfileRegistry | None = None,
    baudrate: int = 115200,
    rtscts: bool = False,
    xonxoff: bool = False,
    initial_dtr: bool | None = None,
    initial_rts: bool | None = None,
    connect_timeout: float = 5.0,
    **backend_kwargs: Any,
) -> FlashSession:
    """Create a :class:`FlashSession` from a transport or URL with auto-wired backend and probes."""
    if backend is None and backend_kwargs:
        raise ValueError("backend_kwargs require an explicit backend name")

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

    backend_reg = _build_backend_registry(backend, backend_kwargs)
    if probes is not None:
        selected_probes: Sequence[str] | None = probes
    elif backend is not None and backend in _BACKEND_ENTRIES:
        selected_probes = _BACKEND_ENTRIES[backend].default_probes
    else:
        selected_probes = None

    probe_reg = _build_probe_registry(selected_probes)
    return FlashSession(
        resolved_transport,
        reset=reset,
        probes=probe_reg,
        backends=backend_reg,
        profiles=profiles,
    )


create_session = open_session


def _validate_bauds(bauds: Sequence[int]) -> tuple[int, ...]:
    if not bauds:
        raise ValueError("bauds must be a non-empty sequence of positive integers")
    validated: list[int] = []
    for baud in bauds:
        if isinstance(baud, bool) or not isinstance(baud, int) or baud <= 0:
            raise ValueError(f"baudrate must be a positive int, got {baud!r}")
        if baud not in validated:
            validated.append(baud)
    return tuple(validated)


def _resolve_probe_candidates(
    backends: Sequence[str] | None,
    probes: Sequence[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    backend_names: tuple[str, ...] = ()
    if backends is not None:
        dedup_backends = tuple(dict.fromkeys(backends))
        for b in dedup_backends:
            get_backend_entry(b)
        backend_names = dedup_backends

    if probes is not None:
        dedup_probes = tuple(dict.fromkeys(probes))
        for p in dedup_probes:
            if p not in _PROBE_FACTORIES:
                available = ", ".join(sorted(_PROBE_FACTORIES)) or "(none)"
                raise KeyError(f"Unknown probe {p!r}; registered: {available}")
        return backend_names, dedup_probes

    if backends is not None:
        collected: list[str] = []
        for b in backend_names:
            for p in _BACKEND_ENTRIES[b].default_probes:
                if p not in collected:
                    collected.append(p)
        return backend_names, tuple(collected)

    return backend_names, tuple(_PROBE_FACTORIES)


def _zerostack_per_request_timeout(probe_timeout: float) -> float:
    return probe_timeout * _ZEROSTACK_PER_REQ_FACTOR


def _ezsp_rstack_timeout_s(probe_timeout: float) -> float:
    return max(probe_timeout * 2.0, _EZSP_RSTACK_MIN_TIMEOUT_S)


_PROBE_BUDGET_HEADROOM_S: float = 0.050


def _probe_budget_s(name: str, probe_timeout: float) -> float:
    factory = _PROBE_FACTORIES.get(name)
    if factory is ZeroStackProbe:
        base = _zerostack_per_request_timeout(probe_timeout) * _ZEROSTACK_MAX_STEPS
    elif factory is EzspProbe:
        base = _ezsp_rstack_timeout_s(probe_timeout) + probe_timeout * (_EZSP_MAX_STEPS - 1)
    elif factory is ZnpProbe:
        base = probe_timeout * 2.0
    else:
        base = probe_timeout
    return base + _PROBE_BUDGET_HEADROOM_S


def _instantiate_probe_for_auto(name: str, timeout: float) -> AppProbe:
    factory = _PROBE_FACTORIES[name]
    if factory is ZeroStackProbe:
        return ZeroStackProbe(timeout=_zerostack_per_request_timeout(timeout))
    if factory is ZnpProbe:
        return ZnpProbe(timeout=timeout)
    if factory is SpinelProbe:
        return SpinelProbe(timeout=timeout, fetch_ncp_version=False)
    if factory is EzspProbe:
        return EzspProbe(timeout=_ezsp_rstack_timeout_s(timeout))
    if factory is GeckoBootloaderProbe:
        return GeckoBootloaderProbe(timeout=timeout)
    return factory()


def _infer_backend_name(
    app: AppInfo,
    probe_name: str,
    candidate_backends: tuple[str, ...],
) -> str | None:
    if app.bootloader_backend:
        return app.bootloader_backend
    if len(candidate_backends) == 1:
        return candidate_backends[0]
    owners = [entry.name for entry in _BACKEND_ENTRIES.values() if probe_name in entry.default_probes]
    if len(owners) == 1:
        return owners[0]
    return None


async def _passive_gecko_sniff(
    transport: ByteTransport,
    *,
    timeout_s: float,
    baudrate: int,
) -> AutoProbeResult | None:
    buf = bytearray()
    try:
        async with asyncio.timeout(timeout_s):
            while not has_gecko_prompt(buf):
                chunk = await transport.read(_PASSIVE_READ_CHUNK, timeout=timeout_s)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > _MAX_PASSIVE_BUF_BYTES:
                    del buf[:-_MAX_PASSIVE_BUF_BYTES]
    except TimeoutError:
        pass
    except OSError as err:
        raise TransportError(f"I/O error during passive Gecko sniff: {err}") from err

    if not has_gecko_prompt(buf):
        return None

    banner = parse_gecko_banner(buf)
    metadata: dict[str, str] = {"banner": banner.raw} if banner is not None else {}
    app = AppInfo(
        protocol="gecko_bootloader",
        baudrate=baudrate,
        version=banner.version if banner is not None else None,
        bootloader_backend="gecko",
        metadata=metadata,
    )
    return AutoProbeResult(
        backend="gecko",
        probe="gecko_bootloader",
        baudrate=baudrate,
        info=app,
    )


def _is_probe_eligible_for_baud(
    inst: AppProbe,
    baud: int,
    baud_list: tuple[int, ...],
    *,
    explicit_probes: bool,
) -> bool:
    defaults = inst.default_baudrates
    if not defaults or baud in defaults:
        return True
    # If the caller explicitly requested this probe and none of the requested bauds
    # appear in its default_baudrates, honor the explicit request at every requested baud.
    return explicit_probes and not any(b in defaults for b in baud_list)


def _probes_for_baud(
    baud: int,
    baud_list: tuple[int, ...],
    candidate_probes: tuple[str, ...],
    probe_instances: Mapping[str, AppProbe],
    *,
    explicit_probes: bool,
) -> list[str]:
    priority = _PROBE_PRIORITY_115200 if baud == 115200 else _PROBE_PRIORITY_HIGH_BAUD
    rank = {name: idx for idx, name in enumerate(priority)}
    eligible = [
        name
        for name in candidate_probes
        if _is_probe_eligible_for_baud(
            probe_instances[name],
            baud,
            baud_list,
            explicit_probes=explicit_probes,
        )
    ]
    return sorted(eligible, key=lambda name: rank.get(name, len(rank)))


def _is_network_transport(transport: ByteTransport | str | os.PathLike[str]) -> bool:
    if isinstance(transport, (str, os.PathLike)):
        return os.fspath(transport).lower().startswith(_NETWORK_URL_SCHEMES)
    if unwrap_tcp_transport(transport) is not None:
        return True
    current: object = transport
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        url = getattr(current, "url", None)
        if isinstance(url, str) and url.lower().startswith(_NETWORK_URL_SCHEMES):
            return True
        inner = getattr(current, "inner", None)
        if inner is None:
            break
        current = inner
    return False


def _default_probe_timeout_s(transport: ByteTransport | str | os.PathLike[str]) -> float:
    return _DEFAULT_NETWORK_PROBE_TIMEOUT_S if _is_network_transport(transport) else _DEFAULT_SERIAL_PROBE_TIMEOUT_S


async def auto_probe(
    transport: ByteTransport | str | os.PathLike[str],
    *,
    backends: Sequence[str] | None = None,
    probes: Sequence[str] | None = None,
    bauds: Sequence[int] = (460800, 115200),
    passive_timeout_s: float = 0.025,
    probe_timeout_s: float | None = None,
    initial_dtr: bool | None = None,
    initial_rts: bool | None = None,
) -> AutoProbeResult | None:
    """Fast target identification without hardware resets or bootloader entry.

    Non-resetting probes run before ``ezsp`` at each baud; ``ezsp`` sends ASH ``RST``
    (``1A C0 38 BC 7E``), which performs a clean software reset of an EmberZNet NCP.
    """
    passive_timeout = require_non_negative_float(passive_timeout_s, "passive_timeout_s")
    resolved_probe_timeout = _default_probe_timeout_s(transport) if probe_timeout_s is None else probe_timeout_s
    probe_timeout = require_positive_float(resolved_probe_timeout, "probe_timeout_s")
    baud_list = _validate_bauds(bauds)
    candidate_backends, candidate_probes = _resolve_probe_candidates(backends, probes)

    if not candidate_probes:
        return None

    probe_instances = {name: _instantiate_probe_for_auto(name, probe_timeout) for name in candidate_probes}
    explicit_probes = probes is not None

    async def _scan(active_transport: ByteTransport) -> AutoProbeResult | None:
        serial_transport = active_transport if isinstance(active_transport, SerialControl) else None
        raw_initial_baud = serial_transport.baudrate if serial_transport is not None else None
        baud_changed = False
        matched: AutoProbeResult | None = None
        primary_exc: BaseException | None = None

        seen_non_serial: set[str] = set()
        try:
            for baud in baud_list:
                group = _probes_for_baud(
                    baud,
                    baud_list,
                    candidate_probes,
                    probe_instances,
                    explicit_probes=explicit_probes,
                )
                if not group:
                    continue
                if serial_transport is not None:
                    if serial_transport.baudrate != baud:
                        _LOGGER.debug("auto_probe switching baudrate to %d", baud)
                        await serial_transport.set_baudrate(baud)
                        baud_changed = True
                else:
                    group = [name for name in group if name not in seen_non_serial]
                    if not group:
                        continue
                    seen_non_serial.update(group)

                if baud == 115200 and passive_timeout > 0 and "gecko_bootloader" in probe_instances:
                    passive_hit = await _passive_gecko_sniff(
                        active_transport,
                        timeout_s=passive_timeout,
                        baudrate=baud,
                    )
                    if passive_hit is not None:
                        matched = passive_hit
                        return matched

                for probe_name in group:
                    probe = probe_instances[probe_name]
                    await active_transport.clear_rx()
                    budget = _probe_budget_s(probe_name, probe_timeout)
                    try:
                        async with asyncio.timeout(budget):
                            app = await probe.probe(active_transport)
                    except TimeoutError:
                        _LOGGER.debug("auto_probe %s timed out at %d baud", probe_name, baud)
                        app = None
                    if app is not None:
                        raw_baud = serial_transport.baudrate if serial_transport is not None else None
                        effective_baud = raw_baud if raw_baud is not None else baud
                        if app.baudrate is None:
                            app = replace(app, baudrate=effective_baud)
                        matched = AutoProbeResult(
                            backend=_infer_backend_name(app, probe_name, candidate_backends),
                            probe=probe_name,
                            baudrate=effective_baud,
                            info=app,
                        )
                        return matched
            return None
        except BaseException as err:
            primary_exc = err
            raise
        finally:
            if (
                matched is None
                and baud_changed
                and raw_initial_baud is not None
                and serial_transport is not None
                and serial_transport.baudrate != raw_initial_baud
            ):
                try:
                    await serial_transport.set_baudrate(raw_initial_baud)
                except (TransportError, OSError) as restore_err:
                    if primary_exc is None:
                        raise
                    _LOGGER.debug(
                        "Failed to restore baudrate %d after probe error: %s",
                        raw_initial_baud,
                        restore_err,
                    )

    if isinstance(transport, (str, os.PathLike)):
        if initial_dtr is not None or initial_rts is not None:
            resolved = transport_from_url(
                transport,
                baudrate=baud_list[0],
                initial_dtr=initial_dtr,
                initial_rts=initial_rts,
            )
            await resolved.open()
            try:
                return await _scan(resolved)
            finally:
                await resolved.close(clear_lines=False)

        # Pass 1: (DTR=False, RTS=False) — zero reset risk across direct and NPN topologies.
        rx_seen = False

        def _mark_rx(chunk: bytes) -> None:
            nonlocal rx_seen
            if chunk:
                rx_seen = True

        pass1 = transport_from_url(
            transport,
            baudrate=baud_list[0],
            initial_dtr=False,
            initial_rts=False,
        )
        is_serial = isinstance(pass1, SerialControl)
        tapped_pass1 = wire_tap(pass1, on_rx=_mark_rx)
        await pass1.open()
        try:
            hit = await _scan(tapped_pass1)
            if hit is not None or rx_seen or not is_serial:
                return hit
        finally:
            await pass1.close(clear_lines=False)

        # Pass 2: (DTR=True, RTS=True) — keeps NPN (DTR==RTS) idle while unblocking RTS/CTS.
        pass2 = transport_from_url(
            transport,
            baudrate=baud_list[0],
            initial_dtr=True,
            initial_rts=True,
        )
        await pass2.open()
        try:
            return await _scan(pass2)
        finally:
            await pass2.close(clear_lines=False)

    return await _scan(transport)


def _register_builtins() -> None:
    register_probe("zerostack", ZeroStackProbe, replace=True)
    register_probe("ezsp", EzspProbe, replace=True)
    register_probe("znp", ZnpProbe, replace=True)
    register_probe("spinel", SpinelProbe, replace=True)
    register_probe("gecko_bootloader", GeckoBootloaderProbe, replace=True)

    register_backend(
        "sbl",
        SblBackend,
        default_probes=("zerostack", "znp", "spinel"),
        accepted_formats=(FirmwareFormat.IHEX,),
        segment_alignment=4,
        supports_read_memory=True,
        default_entry_mode="hardware_only",
        supports_secondary_ieee=True,
        replace=True,
    )
    register_backend(
        "gecko",
        GeckoBackend,
        default_probes=("gecko_bootloader", "ezsp", "spinel", "zerostack"),
        accepted_formats=(FirmwareFormat.GBL3,),
        supports_read_memory=False,
        default_entry_mode="app_only",
        supports_crash_loop_detection=True,
        replace=True,
    )
    register_backend(
        "esp",
        EspBackend,
        default_probes=(),
        accepted_formats=(FirmwareFormat.ESP_APP, FirmwareFormat.ESP_FULL, FirmwareFormat.RAW_BIN),
        supports_read_memory=True,
        default_entry_mode="hardware_only",
        replace=True,
    )


_register_builtins()
