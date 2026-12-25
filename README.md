# flash\<io\>

Async cross-vendor firmware flashing and runtime-probing I/O core for embedded radio targets.

Built on `wirespec`, `pygbl`, and `sparsehex`, `flashio` provides a pluggable transport,
bootloader-entry, application-probe, and flashing session API over serial and raw TCP.

## Installation

```bash
pip install flashio
```

Optional extras:

| Extra | Install Command | Purpose |
|---|---|---|
| `gpio` | `pip install "flashio[gpio]"` | Linux GPIO resets via `gpiod`|
| `crypto` | `pip install "flashio[crypto]"` | Encrypted/signed GBL image support via `pygbl[crypto]` |

## Supported Backends

| Backend | Silicon / Target | Image Formats | Notes |
|---|---|---|---|
| `sbl` | TI SimpleLink F2 (`CC13x2/26x2`, `CC13x4/26x4`) | Intel HEX, raw binary | ROM SBL, CCFG validation, CRC32 verify, `erase="full" \| "image"` |
| `gecko` | Silicon Labs EFR32 Series 2 / 3 | GBLv3 | Gecko Bootloader XMODEM-CRC (paired with EZSP/Spinel probes for software entry) |
| `esp` | Espressif ESP32 / ESP32-S3 | Raw binary | ROM/stub loader, `FLASH_DEFL`, MD5 verify |

## Application Probes

Probes identify running application firmware and can trigger software bootloader entry automatically (`entry_mode="auto"`) without hardware reset lines:

| Probe | Protocol | Capabilities |
|---|---|---|
| `ezsp` | Silicon Labs EZSP / ASH | Identify EmberZNet NCP, trigger standalone Gecko Bootloader entry |
| `spinel` | OpenThread Spinel (HDLC) | Identify OT-RCP / MultiPAN firmware, trigger bootloader entry |
| `znp` | TI Z-Stack MT / ZNP | Identify ZNP firmware via `SYS_PING` and decode MT capabilities |
| `zerostack` | ZeroStack Runtime Control | Identify active runtime (ZNP / OT-RCP), switch runtime via `RuntimeSession` |

## Transports & Reset Strategies

### Transports
- **`SerialTransport`** — local UARTs (`/dev/tty*`, `/dev/serial/by-id/...`, `COMx`).
- **`TcpTransport`** — raw TCP serial bridges (`socket://`, `tcp://`) with automatic reconnect support.
- **`transport_from_url()`** — unified factory dispatching URLs and serial device paths.
- **`WireTapTransport`** — transparent RX/TX framing and byte-level tap wrapper for debugging.

### Reset Strategies
- **`DtrRtsReset`** — standard UART DTR/RTS bootloader entry (e.g. TI SBL adapters).
- **`EspClassicReset`** — Espressif DTR/RTS auto-reset for external USB-UART bridges (CP210x, CH340, FTDI).
- **`EspUsbJtagReset`** — Espressif native USB-Serial/JTAG (`303A:1001`) download-mode reset.
- **`Cp210xReset`** — CP210x/CP2102N USB-bridge GPIO latches (Linux per-port sysfs `cp210x` `gpiochip` via `gpiod`, or Windows `CP210xRuntime.dll`).
- **`GpiodReset`** — host-SoC / board-native Linux GPIO lines via `gpiod` resolved by Device Tree (DTS) line name (e.g. embedded Linux gateways).
- **`SlzbOsReset`** — networked SLZB-OS HTTP API bootloader entry and reset.
- **`NoopReset`** — skip hardware reset (manual button press or software-only probe entry).

### USB Serial Device Identity

Read OS-exposed USB descriptor identity (VID/PID, serial number, manufacturer, and product/model string) across Linux sysfs, macOS/pyserial, and Windows (`DEVPKEY_Device_BusReportedDeviceDesc`):

```python
from flashio import read_usb_device_info, read_usb_product_name, usb_product_name

info = read_usb_device_info("/dev/ttyUSB0")
print(info.model)
print(read_usb_product_name("COM7"))
print(usb_product_name(0x10C4, 0xEA60, "0001", reported="SMLIGHT SLZB-07Mg24"))
```

## Quick Start

### 1. Flash a TI Coordinator Over Serial (Async)

```python
import asyncio
from flashio import (
    DtrRtsReset,
    FirmwareImage,
    FlashSession,
    SerialTransport,
)


async def main() -> None:
    image = FirmwareImage.from_file("coordinator.hex")
    async with SerialTransport("/dev/ttyUSB0", baudrate=500000) as transport:
        session = FlashSession(transport, reset=DtrRtsReset())
        result = await session.flash(image, backend="sbl", erase="image")
        print(f"Flashed {result.bytes_written} bytes to {result.target.chip_name}")


asyncio.run(main())
```

### 2. Flash a Networked EFR32 Coordinator (Sync Facade)

For synchronous callers (CLIs, test harnesses, or scripts without an active event loop), use `flash_sync()` with `transport_from_url()`:

```python
from flashio import FirmwareImage, SlzbOsReset, flash_sync

result = flash_sync(
    "socket://192.0.2.50:6638",
    FirmwareImage.from_file("ncp.gbl"),
    backend="gecko",
    profile="EFR32MG24_1024K",
    reset=SlzbOsReset("192.0.2.50"),
)
print(f"Flashed {result.bytes_written} bytes via Gecko {result.target.bootloader_version}")
```

### 3. Non-Destructive Auto-Probe & Auto-Wired Session

Use `auto_probe()` to identify running firmware without hardware resets or bootloader entry (non-resetting probes run before `ezsp` at each baud; `ezsp` performs a clean ASH software reset when reached), and `open_session()` to wire the backend and its default probes automatically:

```python
import asyncio
from flashio import FirmwareImage, auto_probe, open_session


async def main() -> None:
    hit = await auto_probe("/dev/ttyUSB0")
    if hit is not None:
        print(f"Detected {hit.probe} ({hit.backend}) at {hit.baudrate} baud: {hit.info}")

    image = FirmwareImage.from_file("ncp.gbl")
    session = open_session("/dev/ttyUSB0", backend="gecko")
    async with session.transport:
        result = await session.flash(image, backend="gecko")
        print(f"Flashed {result.bytes_written} bytes to {result.target.chip_name}")


asyncio.run(main())
```

## Extending `flashio`

Backends, application probes, silicon/board profiles, and reset strategies are pluggable. Third-party packages can register custom extensions via Python entry points (`flashio.backends`, `flashio.probes`, `flashio.profiles`) or programmatically at runtime.

See [docs/plugins.md](docs/plugins.md) for the protocol interface and registration examples.

## Development

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy --strict src tests
```

## License

Apache-2.0