"""Tests. Run with:  python -m unittest -v"""

from __future__ import annotations

import itertools
import unittest

from cfr import kuhn, rps
from cfr.kuhn import KuhnPoker
from cfr.regret_matching import regret_matching
from cfr.solver import CFRSolver, best_response, expected_values, exploitability


class RegretMatchingTest(unittest.TestCase):
    def test_proportional_to_positive_regret(self):
        self.assertEqual(regret_matching([3.0, 1.0, -5.0]), [0.75, 0.25, 0.0])

    def test_uniform_when_no_positive_regret(self):
        self.assertEqual(regret_matching([0.0, -1.0]), [0.5, 0.5])


class RPSTest(unittest.TestCase):
    def test_self_play_converges_standard(self):
        p0, p1, _ = rps.self_play(rps.STANDARD_PAYOFFS, 20_000, "expected", seed=1)
        for a, b in zip(p0.average_strategy(), rps.KNOWN_NASH["standard"]):
            self.assertAlmostEqual(a, b, delta=0.01)

    def test_self_play_converges_biased(self):
        p0, p1, _ = rps.self_play(rps.BIASED_PAYOFFS, 20_000, "expected", seed=1)
        avg0, avg1 = p0.average_strategy(), p1.average_strategy()
        self.assertLess(rps.exploitability(rps.BIASED_PAYOFFS, avg0, avg1), 0.01)
        for a, b in zip(avg0, rps.KNOWN_NASH["biased"]):
            self.assertAlmostEqual(a, b, delta=0.02)

    def test_learns_best_response_vs_fixed(self):
        learner = rps.train_vs_fixed([0.4, 0.3, 0.3], iterations=2_000)
        self.assertGreater(learner.average_strategy()[1], 0.99)  # Paper beats a Rock-heavy bot

    def test_extensive_form_matches(self):
        game = rps.RPSGame(rps.BIASED_PAYOFFS)
        solver = CFRSolver(game, "cfr+")
        solver.train(2_000)
        self.assertLess(exploitability(game, solver.average_policy()), 1e-3)


class KuhnTest(unittest.TestCase):
    game = KuhnPoker()

    def test_closed_form_equilibria(self):
        for alpha in (0.0, 0.1, 1 / 6, 1 / 3):
            policy = kuhn.nash_policy(alpha)
            self.assertAlmostEqual(expected_values(self.game, policy)[0], kuhn.GAME_VALUE)
            self.assertAlmostEqual(exploitability(self.game, policy), 0.0, places=12)

    def test_best_response_matches_brute_force(self):
        """The clever infoset-level best response must equal the max over
        all 2^6 = 64 pure strategies of the best-responding player."""
        target = kuhn.nash_policy(0.25)
        # Perturb so the best response is strict and interesting.
        target["Q:b"] = {"p": 0.2, "b": 0.8}
        target["J:"] = {"p": 0.5, "b": 0.5}
        for player in (0, 1):
            keys = [k for k in kuhn.infoset_order()
                    if (k.split(":")[1] in ("", "pb")) == (player == 0)]
            brute = max(
                expected_values(self.game, {**target, **{
                    k: {"p": 1.0 - c, "b": float(c)} for k, c in zip(keys, choice)
                }})[player]
                for choice in itertools.product((0, 1), repeat=len(keys))
            )
            value, _ = best_response(self.game, target, player)
            self.assertAlmostEqual(value, brute, places=12)

    def _check_solution(self, policy, tol):
        self.assertLess(exploitability(self.game, policy), tol)
        bet = lambda k: policy[k]["b"]
        alpha = bet("J:")
        self.assertLessEqual(alpha, 1 / 3 + 0.02)
        self.assertAlmostEqual(bet("K:"), 3 * alpha, delta=0.05)
        self.assertAlmostEqual(bet("Q:pb"), alpha + 1 / 3, delta=0.05)
        self.assertAlmostEqual(bet("Q:b"), 1 / 3, delta=0.03)
        self.assertAlmostEqual(bet("J:p"), 1 / 3, delta=0.03)

    def test_vanilla(self):
        solver = CFRSolver(self.game, "vanilla")
        solver.train(5_000)
        self._check_solution(solver.average_policy(), 5e-3)

    def test_vanilla_alternating(self):
        solver = CFRSolver(self.game, "vanilla", alternating=True)
        solver.train(3_000)
        self._check_solution(solver.average_policy(), 1e-3)

    def test_chance_sampling(self):
        solver = CFRSolver(self.game, "chance-sampling", seed=7)
        solver.train(50_000)
        self._check_solution(solver.average_policy(), 1e-2)

    def test_cfr_plus(self):
        solver = CFRSolver(self.game, "cfr+")
        solver.train(2_000)
        self._check_solution(solver.average_policy(), 1e-4)


class ApiAndCliTest(unittest.TestCase):
    def test_cfr_plus_rejects_simultaneous_updates(self):
        with self.assertRaises(ValueError):
            CFRSolver(KuhnPoker(), "cfr+", alternating=False)
        self.assertTrue(CFRSolver(KuhnPoker(), "cfr+").alternating)
        self.assertFalse(CFRSolver(KuhnPoker(), "vanilla").alternating)

    def test_matching_pennies_2x2(self):
        game = rps.RPSGame(((1, -1), (-1, 1)))
        solver = CFRSolver(game, "cfr+")
        solver.train(1_000)
        policy = solver.average_policy()
        self.assertLess(exploitability(game, policy), 1e-3)
        self.assertAlmostEqual(policy["P0"][0], 0.5, delta=0.01)

    def test_load_policy_renormalizes_hand_edits(self):
        import contextlib, io, json, os, tempfile
        from cfr.__main__ import load_policy

        policy = kuhn.nash_policy(1 / 6)
        policy["J:p"] = {"p": 0.5, "b": 0.0}   # forgot to set "p" to 1
        del policy["K:b"]                       # and dropped an infoset
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"policy": policy}, fh)
        try:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                loaded = load_policy(fh.name)
        finally:
            os.unlink(fh.name)
        self.assertEqual(loaded["J:p"], {"p": 1.0, "b": 0.0})
        self.assertNotIn("K:b", loaded)
        self.assertIn("renormalizing", err.getvalue())
        self.assertIn("K:b", err.getvalue())

    def test_rps_rejects_ignored_flags(self):
        import contextlib, io
        from cfr.__main__ import main

        for argv in (["rps", "--extensive", "--mode", "sampled"],
                     ["rps", "--opponent", "1,0,0", "--init-regret", "0"],
                     ["rps", "--variant", "cfr+"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(argv)


if __name__ == "__main__":
    unittest.main()
