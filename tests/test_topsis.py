import numpy as np

from modules.module2_supplier import topsis_score


def test_topsis_hand_computed():
    # Two alternatives, two benefit criteria, equal weights.
    #   A1 = [7, 8], A2 = [9, 6]
    # Worked through by hand (normalize -> weight -> ideal/anti-ideal):
    #   col norms = [sqrt(130), 10]
    #   score(A1) = 0.53277, score(A2) = 0.46723   (sum to 1 for 2 alts)
    matrix = np.array([[7.0, 8.0], [9.0, 6.0]])
    weights = [0.5, 0.5]
    benefit = np.array([True, True])
    scores = topsis_score(matrix, weights, benefit)
    assert np.allclose(scores, [0.53277, 0.46723], atol=1e-4)


def test_topsis_dominant_alternative_scores_one():
    # A dominates B on every benefit criterion -> closeness 1.0 vs 0.0.
    matrix = np.array([[10.0, 10.0], [1.0, 1.0]])
    scores = topsis_score(matrix, [0.5, 0.5], np.array([True, True]))
    assert np.isclose(scores[0], 1.0, atol=1e-6)
    assert np.isclose(scores[1], 0.0, atol=1e-6)


def test_topsis_respects_cost_criterion():
    # Same benefit value; second column is a COST criterion (lower better).
    matrix = np.array([[10.0, 1.0], [10.0, 100.0]])
    scores = topsis_score(matrix, [0.5, 0.5], np.array([True, False]))
    assert scores[0] > scores[1]
