"""A didactic Counterfactual Regret Minimization solver for toy games.

Suggested reading order:
    regret_matching.py -> rps.py -> game.py -> kuhn.py -> solver.py
"""

from .game import CHANCE, Game
from .kuhn import KuhnPoker
from .regret_matching import regret_matching
from .rps import RPSGame
from .solver import CFRSolver, best_response, exploitability, expected_values

__all__ = [
    "CHANCE",
    "Game",
    "KuhnPoker",
    "RPSGame",
    "CFRSolver",
    "regret_matching",
    "best_response",
    "exploitability",
    "expected_values",
]
