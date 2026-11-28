from __future__ import annotations

from collections import Counter


def rule_confidence(
    winner_strength: float,
    opposing_count: int = 0,
    *,
    applicable_count: int = 1,
) -> float:
    """Heuristic rule strength, not a calibrated probability."""
    if winner_strength <= 0:
        return 0.0
    conflict_penalty = 0.12 * opposing_count
    weak_evidence_penalty = 0.08 if applicable_count == 1 else 0.0
    return round(max(0.05, min(0.95, winner_strength - conflict_penalty - weak_evidence_penalty)), 2)


def aggregate_label_strength(fired_rules: list[tuple[str, float]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: Counter[str] = Counter()
    for label, strength in fired_rules:
        totals[label] = totals.get(label, 0.0) + strength
        counts[label] += 1
    # Multiple rules for the same label strengthen it, but not beyond the declared limit.
    return {label: min(0.95, total + (0.03 * (counts[label] - 1))) for label, total in totals.items()}
