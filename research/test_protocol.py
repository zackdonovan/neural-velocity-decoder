import unittest

import numpy as np

from model import TCN
from research.models import Network
from research.run import folds, load, targets_for, templates


class ProtocolTests(unittest.TestCase):
    def test_trial_cross_fit_and_fallback(self):
        y = np.arange(12, dtype=float).reshape(3, 2, 2)
        condition = np.array([1, 1, 2])
        train = np.arange(3)
        _, template, donors = templates(y, condition, train, train, True)
        np.testing.assert_allclose(template, [y[1], y[0], (y[0]+y[1])/2])
        np.testing.assert_array_equal(donors, [1, 1, 0])
        changed = y.copy()
        changed[0] += 100
        np.testing.assert_allclose(templates(changed, condition, train, train, True)[1][0],
                                   template[0])

    def test_fold_purge_and_test_target_isolation(self):
        _, y, _, maze, condition, entries = load()
        for protocol, _, train, valid, fit, test in folds(maze, entries):
            self.assertFalse(np.intersect1d(fit, test).size)
            self.assertFalse(np.intersect1d(train, valid).size)
            self.assertGreaterEqual(entries[valid[0]]["start"] - entries[train[-1]]["stop"], 2)
            if protocol == "rolling":
                self.assertGreaterEqual(entries[test[0]]["start"] - entries[fit[-1]]["stop"], 2)
            else:
                self.assertFalse(np.intersect1d(maze[fit], maze[test]).size)
            changed = y.copy()
            changed[test] += 1000
            original = targets_for(y, condition, train, valid, fit, test)
            altered = targets_for(changed, condition, train, valid, fit, test)
            for before, after in zip(original[:2], altered[:2], strict=True):
                for old, new in zip(before, after, strict=True):
                    np.testing.assert_array_equal(old, new)
            for before, after in zip(original[2:], altered[2:], strict=True):
                np.testing.assert_array_equal(before, after)

    def test_research_tcn_matches_release_forward_and_gradient(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(11, 7, 90)), rng.normal(size=(11, 2))
        release = TCN(7, 32, 90)
        replica = Network("tcn", (7, 90), 7)
        np.testing.assert_allclose(release.forward(x)[0], replica.forward(x)[0])
        original = release.gradient(x, y)[1]
        for key, gradient in zip(release.p, replica.gradient(x, y), strict=True):
            np.testing.assert_allclose(original[key], gradient, atol=1e-12)

    def test_all_architectures_have_scalar_gradient_parity(self):
        rng = np.random.default_rng(18)
        x, y = rng.normal(size=(3, 7, 90)), rng.normal(size=(3, 2))
        for name in ("mlp", "tcn", "undilated", "undilated_wide"):
            network = Network(name, (7, 90), 7)
            grads = network.gradient(x, y)
            for parameters, gradient in zip(network.p, grads, strict=True):
                idx = np.unravel_index(np.argmax(np.abs(gradient)), gradient.shape)
                start = parameters[idx]
                parameters[idx] = start + 1e-6
                plus = np.mean((network.forward(x)[0] - y)**2)
                parameters[idx] = start - 1e-6
                minus = np.mean((network.forward(x)[0] - y)**2)
                parameters[idx] = start
                self.assertAlmostEqual((plus - minus)/2e-6, gradient[idx], places=7)


if __name__ == "__main__":
    unittest.main()
