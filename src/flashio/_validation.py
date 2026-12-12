# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Internal numeric and parameter validation helpers."""

from __future__ import annotations

import math

__all__ = [
    "require_non_negative_float",
    "require_non_negative_int",
    "require_positive_float",
    "require_positive_int",
]


def require_positive_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite positive number (rejecting ``bool``, NaN, and Inf)."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def require_non_negative_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite non-negative number (rejecting ``bool``, NaN, and Inf)."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def require_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a positive integer (rejecting ``bool``)."""
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def require_non_negative_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-negative integer (rejecting ``bool``)."""
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value
