# Extending flash\<io\>

`flashio` separates transport I/O (`ByteTransport`), bootloader entry (`ResetStrategy`),
and flashing protocol (`BootloaderBackend`) so new silicon families and board layouts
can be added without modifying core `flashio`.

> **Scope boundary:** `BootloaderBackend` operates over a byte stream (`ByteTransport`:
> serial or raw TCP). SWD/JTAG debuggers (OpenOCD, J-Link, `nrfutil`) belong in host
> test harnesses rather than behind `ByteTransport`.

## 1. Implementing a Custom `BootloaderBackend`

Implement the `BootloaderBackend` protocol from `flashio.backends.base`:

```python
from flashio.backends.base import BootloaderBackend, EraseMode, WriteProgressCallback
from flashio.events import TargetInfo
from flashio.firmware import FirmwareImage
from flashio.transport.base import ByteTransport


class CustomBackend:
    """Example pluggable UART/TCP bootloader backend."""

    name = "custom_uart"

    async def connect(self, transport: ByteTransport) -> None: ...

    async def identify(self, transport: ByteTransport) -> TargetInfo: ...

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None: ...

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None: ...

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None: ...

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None: ...

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None: ...
```

## 2. Registering via Entry Points (Recommended)

Declare backends, probes, and `wirespec.SiliconProfile` specs in your package's `pyproject.toml`:

```toml
[project.entry-points."flashio.backends"]
custom_uart = "my_package.backend:CustomBackend"

[project.entry-points."flashio.probes"]
custom_probe = "my_package.probes:CustomProbe"

[project.entry-points."flashio.profiles"]
my_chip = "my_package.profiles:MY_SILICON_PROFILE"
```

Once installed, `FlashSession.flash(..., backend="custom_uart")` and `flash_sync(..., backend="custom_uart")`
discover and dispatch to it automatically.

## 3. Programmatic Registration

For internal tools or tests without package entry points, register directly on the registry:

```python
from flashio import BackendRegistry, FlashSession

registry = BackendRegistry.with_defaults()
registry.register(CustomBackend())

session = FlashSession(transport, backends=registry)
result = await session.flash(image, backend="custom_uart")
```

## 4. Custom `ResetStrategy`

Any class with a `name: str` attribute and `async def invoke(self, transport: ByteTransport) -> None`
satisfies the `ResetStrategy` protocol and can be passed to `FlashSession(transport, reset=...)`
or `flash_sync(..., reset=...)`.