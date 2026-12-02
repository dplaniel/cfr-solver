"""
Regret matching -- the learning rule at the heart of CFR.
=========================================================

Everything else in this package is plumbing that decides *where* to apply
regret matching and *what numbers* to feed it. If you understand this file,
you understand the engine; the rest is the chassis.

The idea in one paragraph
-------------------------
Suppose you repeatedly choose among N actions. After each round you can ask,
for every action a, "how much better (or worse) would I have done if I had
played a instead of what I actually did?" That difference is the
*instantaneous regret* for a. Add these up over all rounds and you get the
*cumulative regret* R[a]. Regret matching (Hart & Mas-Colell, 2000) says:

    play each action with probability proportional to its POSITIVE
    cumulative regret; if no action has positive regret, play uniformly.

    sigma[a] = max(R[a], 0) / sum_b max(R[b], 0)

Intuition: an action with large positive regret is one you keep wishing you
had played, so you should play it more. An action with negative regret has
been worse than what you did, so you stop playing it (probability 0) -- but
its regret is remembered, so it can come back if the situation changes.

The guarantee
-------------
Regret matching is a "no-regret" algorithm: the *average* regret per round
goes to zero at rate O(1/sqrt(T)) no matter what the opponent does -- even an
adversarial opponent. In a two-player zero-sum game, if BOTH players have
vanishing average regret, then their *average* strategies converge to a Nash
equilibrium. That one fact is why CFR works. (See THEORY.md, section 2.)
"""

from __future__ import annotations

from typing import Sequence


def regret_matching(cumulative_regrets: Sequence[float]) -> list[float]:
    """Turn cumulative regrets into a probability distribution over actions.

    >>> regret_matching([3.0, 1.0, -5.0])
    [0.75, 0.25, 0.0]
    >>> regret_matching([-1.0, -2.0])   # nothing positive -> uniform
    [0.5, 0.5]
    """
    # Only POSITIVE regret counts. Negative regret means "this action would
    # have done worse than what I actually played" -- no reason to play it.
    positive = [r if r > 0.0 else 0.0 for r in cumulative_regrets]
    total = sum(positive)

    if total > 0.0:
        return [r / total for r in positive]

    # No action has positive regret: we have no evidence favoring anything,
    # so fall back to the uniform distribution. This is also what happens on
    # the very first iteration, when all regrets are zero.
    n = len(cumulative_regrets)
    return [1.0 / n] * n


def normalize(weights: Sequence[float]) -> list[float]:
    """Scale non-negative weights to sum to 1 (uniform if they sum to 0).

    Used to turn the accumulated *strategy sums* into the average strategy.
    """
    total = sum(weights)
    if total > 0.0:
        return [w / total for w in weights]
    n = len(weights)
    return [1.0 / n] * n
