"""
Kuhn poker -- the smallest game that still has real poker in it.
================================================================

Rules (Harold Kuhn, 1950)
-------------------------
* Deck of three cards: Jack < Queen < King.
* Two players each ante 1 chip and are dealt one card; the third is unseen.
* Player 0 ("P1" in most papers) acts first. One bet size: 1 chip.
* Actions are encoded as two letters:
      'p' = pass  -> CHECK if nobody has bet, FOLD if facing a bet
      'b' = bet   -> BET   if nobody has bet, CALL if facing a bet
* Betting sequences ("histories") and who wins:

      p p     both check          -> showdown, winner +1
      b p     P0 bets, P1 folds   -> P0 +1
      b b     P0 bets, P1 calls   -> showdown, winner +2
      p b p   check, bet, fold    -> P1 +1
      p b b   check, bet, call    -> showdown, winner +2

The game tree (one of the six deals shown; P0 holds K, P1 holds Q)::

                       chance: deal (K, Q)
                               |
                      P0 [infoset "K:"]
                     /                  \\
                  p /                    \\ b
                   /                      \\
          P1 [infoset "Q:p"]         P1 [infoset "Q:b"]
            /         \\                /          \\
         p /           \\ b          p /            \\ b
          /             \\            /              \\
      +1 (pp)     P0 ["K:pb"]     +1 (bp)        +2 (bb)
                   /       \\
                p /         \\ b
                 /           \\
             -1 (pbp)     +2 (pbb)

Information sets
----------------
A player sees their own card and the betting so far, never the opponent's
card. So the infoset key is  "<my card>:<history>", e.g.

    "K:"    P0 holds the King, first to act
    "Q:p"   P1 holds the Queen, P0 checked
    "J:pb"  P0 holds the Jack, checked, and is now facing a bet

Each player has 3 cards x 2 decision points = 6 infosets; 12 in total,
each with 2 actions. That is the entire strategy space CFR has to learn.

The equilibrium (known in closed form)
--------------------------------------
Kuhn poker has a one-parameter family of Nash equilibria. For any
alpha in [0, 1/3], P0 plays:
    J: bet (bluff) with prob alpha;           facing a bet: always fold
    Q: always check;                          facing a bet: call w.p. alpha + 1/3
    K: bet (value bet) with prob 3*alpha;     facing a bet: always call
and P1 plays the unique strategy:
    facing a bet:  K call, Q call w.p. 1/3, J fold
    after a check: K bet,  Q check,         J bet (bluff) w.p. 1/3
The game value is -1/18 chip per hand for P0: acting first is a disadvantage.
See THEORY.md section 5 for where these numbers come from.
"""

from __future__ import annotations

from itertools import permutations
from typing import Sequence

from .game import CHANCE, Game

JACK, QUEEN, KING = 0, 1, 2
CARD_NAMES = "JQK"
PASS, BET = "p", "b"

TERMINAL_HISTORIES = frozenset({"pp", "bp", "bb", "pbp", "pbb"})

GAME_VALUE = -1.0 / 18.0  # for player 0, under any equilibrium

# State representation: (cards, history)
#   cards   = None before the deal (chance node), else (p0_card, p1_card)
#   history = string of 'p'/'b' actions taken so far
KuhnState = tuple


class KuhnPoker(Game):
    name = "kuhn"

    def initial_state(self) -> KuhnState:
        return (None, "")

    def is_terminal(self, state: KuhnState) -> bool:
        return state[1] in TERMINAL_HISTORIES

    def current_player(self, state: KuhnState) -> int:
        cards, history = state
        if cards is None:
            return CHANCE
        # Players alternate: P0 acts on even-length histories, P1 on odd.
        return len(history) % 2

    def chance_outcomes(self, state: KuhnState) -> Sequence[tuple[tuple[int, int], float]]:
        # All 3*2 = 6 ordered deals are equally likely.
        deals = list(permutations((JACK, QUEEN, KING), 2))
        return [(deal, 1.0 / len(deals)) for deal in deals]

    def legal_actions(self, state: KuhnState) -> Sequence[str]:
        return (PASS, BET)

    def next_state(self, state: KuhnState, action) -> KuhnState:
        cards, history = state
        if cards is None:
            return (action, "")  # the action at the chance node IS the deal
        return (cards, history + action)

    def returns(self, state: KuhnState) -> tuple[float, float]:
        cards, history = state
        # Who wins a showdown?
        p0_wins_showdown = cards[0] > cards[1]

        if history == "bp":       # P1 folded to P0's bet: P0 takes the antes
            p0 = 1.0
        elif history == "pbp":    # P0 folded to P1's bet
            p0 = -1.0
        elif history == "pp":     # checked down: showdown for the antes
            p0 = 1.0 if p0_wins_showdown else -1.0
        else:                     # "bb" or "pbb": bet and called, showdown for 2
            p0 = 2.0 if p0_wins_showdown else -2.0
        return (p0, -p0)  # zero-sum

    def infoset_key(self, state: KuhnState) -> str:
        cards, history = state
        player = len(history) % 2
        # THIS LINE is where imperfect information lives: the key contains
        # only the acting player's own card, not the opponent's.
        return f"{CARD_NAMES[cards[player]]}:{history}"

    # ---- cosmetics ------------------------------------------------------

    def action_name(self, infoset_key: str, action) -> str:
        facing_bet = infoset_key.endswith("b")
        if action == PASS:
            return "fold" if facing_bet else "check"
        return "call" if facing_bet else "bet"

    def describe_infoset(self, infoset_key: str) -> str:
        card, history = infoset_key.split(":")
        name = {"J": "Jack", "Q": "Queen", "K": "King"}[card]
        situation = {
            "": "P0 first to act",
            "p": "P1 after P0 checks",
            "b": "P1 facing P0's bet",
            "pb": "P0 checked, facing P1's bet",
        }[history]
        return f"{name:5s} | {situation}"


def infoset_order() -> list[str]:
    """All 12 infosets in a reading-friendly order (by player, then spot)."""
    keys = []
    for history in ("", "pb", "p", "b"):
        for card in "JQK":
            keys.append(f"{card}:{history}")
    return keys


def nash_policy(alpha: float = 1.0 / 6.0) -> dict[str, dict[str, float]]:
    """The closed-form Kuhn equilibrium for a given alpha in [0, 1/3].

    Handy for testing: its exploitability must be exactly 0 and its value
    for P0 exactly -1/18.
    """
    if not 0.0 <= alpha <= 1.0 / 3.0:
        raise ValueError("alpha must lie in [0, 1/3]")

    def bet(prob: float) -> dict[str, float]:
        return {PASS: 1.0 - prob, BET: prob}

    return {
        # Player 0, opening decision: probability of betting.
        "J:": bet(alpha),
        "Q:": bet(0.0),
        "K:": bet(3.0 * alpha),
        # Player 0, checked and facing a bet: probability of calling.
        "J:pb": bet(0.0),
        "Q:pb": bet(alpha + 1.0 / 3.0),
        "K:pb": bet(1.0),
        # Player 1 after a check: probability of betting.
        "J:p": bet(1.0 / 3.0),
        "Q:p": bet(0.0),
        "K:p": bet(1.0),
        # Player 1 facing a bet: probability of calling.
        "J:b": bet(0.0),
        "Q:b": bet(1.0 / 3.0),
        "K:b": bet(1.0),
    }
