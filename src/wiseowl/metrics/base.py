"""Shared metric helpers."""

from __future__ import annotations

from ..models import MetricResult, MetricStatus

__all__ = ["clamp_score", "unavailable"]


def unavailable(name: str, reason: str) -> MetricResult:
    """A metric that could not be computed. Never a silent zero (B-GEN-01)."""
    return MetricResult(name=name, score=None, status=MetricStatus.UNAVAILABLE, reason=reason)


def clamp_score(value: float) -> float:
    """Guard against float drift pushing a score outside [0, 10]."""
    return min(max(value, 0.0), 10.0)
