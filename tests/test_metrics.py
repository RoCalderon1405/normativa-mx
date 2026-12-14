import pytest

from evals.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_guide_example_precision_and_recall():
    # Guide § 27.1: 2 of top 5 relevant, 4 known relevant -> P@5 = 2/5, R@5 = 2/4.
    retrieved = ["A:art1:0", "X:art9:0", "A:art2:0", "Y:art3:0", "Z:art4:0"]
    expected = {"A:art1", "A:art2", "A:art5", "A:art6"}
    assert precision_at_k(retrieved, expected, 5) == pytest.approx(2 / 5)
    assert recall_at_k(retrieved, expected, 5) == pytest.approx(2 / 4)


def test_two_chunks_of_same_article_count_once_for_recall():
    retrieved = ["A:art1:frI:0", "A:art1:frII:1"]
    assert recall_at_k(retrieved, {"A:art1", "A:art2"}, 5) == pytest.approx(0.5)


def test_prefix_match_does_not_confuse_art1_with_art11():
    assert reciprocal_rank(["A:art11:0", "A:art1:0"], {"A:art1"}) == pytest.approx(0.5)


def test_mrr_guide_example():
    # First hits at ranks 1 and 3 -> MRR (1 + 1/3) / 2.
    rr = [reciprocal_rank(["A:art1:0"], {"A:art1"}), reciprocal_rank(["x", "y", "A:art1:0"], {"A:art1"})]
    assert sum(rr) / 2 == pytest.approx(0.6667, abs=1e-3)


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k(["A:art1:0", "A:art2:0"], {"A:art1", "A:art2"}, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x"], {"A:art1"}, 10) == 0.0
