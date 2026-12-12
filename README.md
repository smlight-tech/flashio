# flashio

Async cross-silicon firmware flashing and runtime-probing I/O core (Apache-2.0).

Built on `wirespec`, `pygbl`, and `sparsehex`, `flashio` provides a pluggable async
transport, bootloader-entry, application-probe, and flashing session API for embedded
radio targets.

## Installation

```bash
pip install flashio
pip install "flashio[gpio]"    # Linux GPIO reset patterns via gpiod
pip install "flashio[crypto]"  # Encrypted/signed GBL support via pygbl[crypto]
```

## Quick Start

```python
import asyncio
from flashio import (
    DtrRtsResetStrategy,
    FirmwareImage,
    FlashSession,
    RuntimeMode,
    RuntimeSession,
    SerialTransport,
    TcpTransport,
)


async def flash_ti_serial() -> None:
    image = FirmwareImage.from_file("coordinator.hex")
    async with SerialTransport("/dev/ttyUSB0", baudrate=500000) as transport:
        session = FlashSession(transport, reset=DtrRtsResetStrategy())
        result = await session.flash(image, backend="sbl")
        print(f"Flashed {result.bytes_written} bytes to {result.target.chip_name}")


async def flash_efr32_gbl() -> None:
    image = FirmwareImage.from_file("ncp.gbl")
    async with SerialTransport("/dev/ttyUSB0", baudrate=115200, rtscts=True) as transport:
        session = FlashSession(transport)
        result = await session.flash(image, backend="gecko", profile="EFR32MG24_1024K")
        print(f"Flashed {result.bytes_written} bytes via Gecko {result.target.bootloader_version}")


async def switch_zerostack_runtime() -> None:
    async with TcpTransport.from_uri("socket://192.168.1.50:6638") as transport:
        runtime = RuntimeSession(transport)
        outcome = await runtime.select_runtime(RuntimeMode.OT_RCP)
        print(f"Switched to {outcome.target_mode.name}")


asyncio.run(flash_ti_serial())
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```
