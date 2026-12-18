#!/usr/bin/env python3
# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Non-destructive serial and TCP transport soak validator using ``flashio.auto_probe``."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Sequence

from flashio import AppInfo, AutoProbeResult, FlasherError, auto_probe


def _normalize_target(port: str | None, tcp: str | None) -> tuple[str, str]:
    if port is not None:
        return "serial", port
    assert tcp is not None
    if tcp.lower().startswith(("socket://", "tcp://")):
        return "tcp", tcp
    return "tcp", f"socket://{tcp}"


def _fingerprint(result: AutoProbeResult) -> tuple[str | None, str, int, str | None]:
    version = result.info.version if isinstance(result.info, AppInfo) else None
    return (result.backend, result.probe, result.baudrate, version)


def _percentile_ms(samples_ms: Sequence[float], pct: float) -> float:
    if not samples_ms:
        return 0.0
    ordered = sorted(samples_ms)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


async def _run_soak(
    target_url: str,
    *,
    mode: str,
    iterations: int,
    backends: Sequence[str] | None,
    probes: Sequence[str] | None,
    bauds: Sequence[int],
    passive_timeout_s: float,
    probe_timeout_s: float | None,
) -> int:
    passed = 0
    errors = 0
    misses = 0
    unexpected_resets = 0
    latencies_ms: list[float] = []
    baseline: tuple[str | None, str, int, str | None] | None = None

    print(f"Soak target: {target_url} ({mode}), iterations={iterations}, bauds={list(bauds)}")
    for idx in range(1, iterations + 1):
        started = time.perf_counter()
        try:
            result = await auto_probe(
                target_url,
                backends=backends,
                probes=probes,
                bauds=bauds,
                passive_timeout_s=passive_timeout_s,
                probe_timeout_s=probe_timeout_s,
            )
        except (FlasherError, OSError) as err:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_ms.append(elapsed_ms)
            errors += 1
            print(f"  [{idx:02d}/{iterations:02d}] ERROR ({elapsed_ms:6.1f} ms): {err}")
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(elapsed_ms)

        if result is None:
            misses += 1
            print(f"  [{idx:02d}/{iterations:02d}] MISS  ({elapsed_ms:6.1f} ms): no probe matched")
            continue

        fp = _fingerprint(result)
        if baseline is None:
            baseline = fp
            passed += 1
            print(
                f"  [{idx:02d}/{iterations:02d}] OK    ({elapsed_ms:6.1f} ms): "
                f"backend={fp[0] or '-'} probe={fp[1]} baud={fp[2]} version={fp[3] or '-'}"
            )
            continue

        if fp != baseline:
            unexpected_resets += 1
            tag = "BOOTLOADER" if result.probe == "gecko_bootloader" else "DRIFT"
            print(f"  [{idx:02d}/{iterations:02d}] {tag:<10} ({elapsed_ms:6.1f} ms): expected={baseline} got={fp}")
            continue

        passed += 1

    min_ms = min(latencies_ms) if latencies_ms else 0.0
    p50_ms = _percentile_ms(latencies_ms, 50.0)
    p95_ms = _percentile_ms(latencies_ms, 95.0)
    ok = passed == iterations and errors == 0 and misses == 0 and unexpected_resets == 0

    print()
    print(f"Result:            {'PASS' if ok else 'FAIL'}")
    print(f"Iterations passed: {passed}/{iterations}")
    print(f"Errors / misses:   {errors} / {misses}")
    print(f"Unexpected resets: {unexpected_resets}")
    print(f"Cycle time (ms):   min={min_ms:.1f}  p50={p50_ms:.1f}  p95={p95_ms:.1f}")
    return 0 if ok else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_transport_soak.py",
        description="Run consecutive non-destructive flashio.auto_probe cycles over serial or TCP.",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--port", help="Serial port path (e.g. COM5, COM12, /dev/ttyUSB0)")
    target.add_argument("--tcp", help="TCP bridge endpoint (host:port or socket://host:port)")
    parser.add_argument("--iterations", type=int, default=20, help="Number of back-to-back cycles (default: 20)")
    parser.add_argument("--backends", nargs="+", help="Optional backend filter (e.g. gecko sbl)")
    parser.add_argument("--probes", nargs="+", help="Optional probe filter (e.g. znp ezsp spinel)")
    parser.add_argument(
        "--bauds",
        nargs="+",
        type=int,
        default=[460800, 115200],
        help="Baudrates to sweep in order (default: 460800 115200)",
    )
    parser.add_argument(
        "--passive-timeout",
        type=float,
        default=0.025,
        help="Passive RX sniff timeout at 115200 in seconds (default: 0.025)",
    )
    parser.add_argument(
        "--probe-timeout",
        type=float,
        default=None,
        help="Per-probe active timeout in seconds (default: auto 0.050s serial / 0.500s TCP)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.iterations <= 0:
        print("Error: --iterations must be positive", file=sys.stderr)
        return 2
    mode, target_url = _normalize_target(args.port, args.tcp)
    return asyncio.run(
        _run_soak(
            target_url,
            mode=mode,
            iterations=args.iterations,
            backends=args.backends,
            probes=args.probes,
            bauds=args.bauds,
            passive_timeout_s=args.passive_timeout,
            probe_timeout_s=args.probe_timeout,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
