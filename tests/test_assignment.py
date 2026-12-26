"""Run with: python -m pytest tests"""
import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

from llp.methods.assignment import COST_SCALE, assign_bag


def cost(probs, labels):
    return -np.log(probs[np.arange(len(probs)), labels]).sum()


def test_matches_enumeration():
    rng = np.random.default_rng(0)
    for _ in range(20):
        probs, counts = rng.dirichlet(np.ones(3), 6), np.array([3, 2, 1])
        candidates = set(itertools.permutations(np.repeat(np.arange(3), counts)))
        best = min(cost(probs, np.array(c)) for c in candidates)
        assert abs(cost(probs, assign_bag(probs, counts)) - best) <= 6 / COST_SCALE


def test_is_optimal_and_satisfies_the_counts_for_large_bags():
    rng = np.random.default_rng(0)
    for size, classes in ((16, 100), (64, 10), (128, 100)):
        probs = rng.dirichlet(np.full(classes, 0.3), size).clip(1e-9)
        counts = np.bincount(rng.integers(0, classes, size), minlength=classes)
        labels = assign_bag(probs, counts)
        assert np.array_equal(np.bincount(labels, minlength=classes), counts)
        slots = np.repeat(np.arange(classes), counts)
        rows, columns = linear_sum_assignment(-np.log(probs[:, slots]))
        assert abs(cost(probs, labels) - cost(probs, slots[columns][np.argsort(rows)])) <= size / COST_SCALE
