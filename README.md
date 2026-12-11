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

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```
