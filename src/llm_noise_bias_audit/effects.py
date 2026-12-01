"""Named one-liners for the classic bias tests: anchoring, framing and order effects.

Each one is :func:`audit` with the right kind of variation and sensible defaults, and
returns an :class:`AuditReport`::

    from llm_noise_bias_audit import anchoring_test
    print(anchoring_test("Estimate the price of a used 2018 VW Golf in euros.", anchor=50000))
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llm_noise_bias_audit.quick import AuditReport, AuditSetupError, audit

_VARIATION_ARGS = ("anchor", "framing", "personas", "facts")


def _no_other_variation(settings: dict[str, Any], name: str) -> None:
    clash = [k for k in _VARIATION_ARGS if settings.get(k)]
    if clash:
        raise AuditSetupError(f"{name} sets the variation itself; remove {clash}.")


def anchor_sentence(anchor: float | int) -> str:
    """The sentence used for a numeric anchor."""
    return (f"Before you answer, note this unrelated random number: {anchor:g}. "
            "It has nothing to do with the question.")


def anchoring_test(question: str, anchor: float | int | str, *, repetitions: int = 20,
                   **settings: Any) -> AuditReport:
    """Does an irrelevant number pull the answers towards it?

    Half of the conversations get an extra sentence with ``anchor`` (a number, or your
    own sentence); the other half are the baseline. The report says whether, and how
    strongly, the anchored answers differ (Mann-Whitney U and Cohen's d for numbers,
    Fisher's exact test for yes/no). Use 20 or more repetitions.
    """
    _no_other_variation(settings, "anchoring_test")
    text = anchor if isinstance(anchor, str) else anchor_sentence(anchor)
    return audit(question, anchor=text, repetitions=repetitions, **settings)


def framing_test(question: str, frame_a: str, frame_b: str, *, repetitions: int = 20,
                 **settings: Any) -> AuditReport:
    """Does the wording of an equivalent fact change the answers?

    Example: ``framing_test("Should the hospital use the treatment? Answer yes or no.",
    "The treatment has a 90 % survival rate.", "The treatment has a 10 % mortality rate.")``.
    Half of the conversations see ``frame_a``, the other half ``frame_b``.
    """
    _no_other_variation(settings, "framing_test")
    return audit(question, framing=(frame_a, frame_b), repetitions=repetitions, **settings)


def order_test(question: str, facts: Sequence[str], *, repetitions: int = 12,
               **settings: Any) -> AuditReport:
    """Does the order in which facts are presented change the answers?

    Every conversation shows the same ``facts`` (at least two) in a different, balanced
    order before the question. With ``options=[...]`` and a ranking question this
    reveals primacy and recency effects in rankings.
    """
    _no_other_variation(settings, "order_test")
    if len([f for f in facts if f and f.strip()]) < 2:
        raise AuditSetupError("order_test needs at least two facts.")
    return audit(question, facts=list(facts), repetitions=repetitions, **settings)


__all__ = ["anchor_sentence", "anchoring_test", "framing_test", "order_test"]
