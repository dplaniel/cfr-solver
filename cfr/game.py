"""
A minimal interface for two-player extensive-form games.
=======================================================

The CFR solver in ``solver.py`` never mentions cards, bets or rocks. It only
talks to a game through the handful of methods below. This mirrors how real
poker solvers are built: the *game abstraction* (what are the histories, who
acts, what do they know, what are the payoffs) is separate from the
*equilibrium-finding algorithm*. Swap in a different ``Game`` and the same
solver solves it.

Vocabulary (formal definitions in THEORY.md, section 3)
------------------------------------------------------
history / state
    Everything that has happened so far, *including hidden information*
    (e.g. both players' cards). The solver sees the full state; the players
    do not.

chance node
    A state where "nature" acts, e.g. dealing cards. Chance plays a fixed,
    known distribution -- it is not trying to win.

decision node
    A state where a player chooses an action.

information set (infoset)
    The set of states a player *cannot tell apart*. In Kuhn poker, if I hold
    the King and you checked, I don't know whether you hold the Jack or the
    Queen -- those two states form one infoset. A player's strategy can only
    depend on the infoset, never on the hidden state. We identify infosets
    by a string key, e.g. ``"K:p"``.

terminal node
    The game is over; each player receives a payoff.

States must be *hashable* (tuples/strings), because the best-response code
memoizes values by state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Hashable, Sequence

# Sentinel "player id" for nature / the dealer.
CHANCE = -1

State = Hashable
Action = Any


class Game(ABC):
    """Abstract two-player extensive-form game with perfect recall."""

    num_players: int = 2
    name: str = "game"

    # ---- tree structure -------------------------------------------------

    @abstractmethod
    def initial_state(self) -> State:
        """The root of the game tree."""

    @abstractmethod
    def is_terminal(self, state: State) -> bool:
        """True if the game is over at ``state``."""

    @abstractmethod
    def returns(self, state: State) -> Sequence[float]:
        """Payoff for each player at a terminal state (zero-sum: they sum to 0)."""

    @abstractmethod
    def current_player(self, state: State) -> int:
        """Index of the player to act, or ``CHANCE`` at a chance node."""

    @abstractmethod
    def legal_actions(self, state: State) -> Sequence[Action]:
        """Actions available at a decision node. Must be identical for every
        state in the same information set (otherwise the player could tell
        the states apart by looking at the menu!)."""

    @abstractmethod
    def chance_outcomes(self, state: State) -> Sequence[tuple[Action, float]]:
        """At a chance node: list of (outcome, probability)."""

    @abstractmethod
    def next_state(self, state: State, action: Action) -> State:
        """The state reached by taking ``action`` at ``state``."""

    # ---- information ----------------------------------------------------

    @abstractmethod
    def infoset_key(self, state: State) -> str:
        """A string naming the information set of the player to act.

        Two states get the same key exactly when the acting player cannot
        distinguish them. This function *is* the definition of what the
        player knows.
        """

    # ---- cosmetics ------------------------------------------------------

    def action_name(self, infoset_key: str, action: Action) -> str:
        """Human-readable label for an action (used only for printing)."""
        return str(action)

    def describe_infoset(self, infoset_key: str) -> str:
        """Human-readable description of an infoset (used only for printing)."""
        return infoset_key
