import pytest

from components.embedding_lab.similarity import (
    cosine_distance,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    is_unit_normalized,
    l2_norm,
    manhattan_distance,
    normalize_vector,
)


@pytest.mark.parametrize("metric", [cosine_similarity, cosine_distance, euclidean_distance,
                                     manhattan_distance, dot_product])
def test_pair_metrics_reject_empty_vectors(metric):
    with pytest.raises(ValueError, match="empty"):
        metric([], [])


@pytest.mark.parametrize("metric", [cosine_similarity, cosine_distance, euclidean_distance,
                                     manhattan_distance, dot_product])
def test_pair_metrics_reject_mismatched_dimensions(metric):
    with pytest.raises(ValueError, match="matching dimensions"):
        metric([1], [1, 2])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("metric", [cosine_similarity, cosine_distance, euclidean_distance,
                                     manhattan_distance, dot_product])
def test_pair_metrics_reject_non_finite_values(metric, bad):
    with pytest.raises(ValueError, match="finite"):
        metric([bad], [1])


@pytest.mark.parametrize("metric", [l2_norm, is_unit_normalized, normalize_vector])
def test_vector_helpers_reject_empty_and_non_finite_inputs(metric):
    with pytest.raises(ValueError, match="empty"):
        metric([])
    with pytest.raises(ValueError, match="finite"):
        metric([float("nan")])
    with pytest.raises(ValueError, match="finite"):
        metric([float("inf")])


@pytest.mark.parametrize("vectors, expected", [
    (([1, 2], [1, 2]), 1),
    (([1, 0], [0, 1]), 0),
    (([1, 0], [-1, 0]), -1),
])
def test_cosine_similarity(vectors, expected):
    assert cosine_similarity(*vectors) == pytest.approx(expected)
    assert isinstance(cosine_similarity(*vectors), float)


@pytest.mark.parametrize("vectors, expected", [
    (([1, 0], [1, 0]), 0),
    (([1, 0], [0, 1]), 1),
    (([1, 0], [-1, 0]), 2),
])
def test_cosine_distance(vectors, expected):
    assert cosine_distance(*vectors) == pytest.approx(expected)
    assert isinstance(cosine_distance(*vectors), float)


@pytest.mark.parametrize("metric", [cosine_similarity, cosine_distance])
def test_cosine_rejects_zero_vectors(metric):
    with pytest.raises(ValueError, match="zero vectors"):
        metric([0, 0], [1, 2])


def test_euclidean_distance_examples_and_zero_vector():
    assert euclidean_distance([1, 2], [4, 6]) == pytest.approx(5.0)
    assert euclidean_distance([1, 2], [1, 2]) == pytest.approx(0.0)
    assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5.0)


def test_manhattan_distance_examples_and_zero_vector():
    assert manhattan_distance([1, 2], [4, 6]) == pytest.approx(7.0)
    assert manhattan_distance([1, 2], [1, 2]) == pytest.approx(0.0)
    assert manhattan_distance([0, 0], [3, -4]) == pytest.approx(7.0)


def test_dot_product_examples_and_zero_vector():
    assert dot_product([1, 2, 3], [4, 5, 6]) == pytest.approx(32.0)
    assert dot_product([1, 0], [0, 1]) == pytest.approx(0.0)
    assert dot_product([0, 0], [3, 4]) == pytest.approx(0.0)


def test_norm_unit_detection_and_normalization():
    assert l2_norm([3, 4]) == pytest.approx(5.0)
    assert isinstance(l2_norm([3, 4]), float)
    assert is_unit_normalized([1, 0])
    assert not is_unit_normalized([3, 4])
    assert not is_unit_normalized([0, 0])
    assert is_unit_normalized([1.00001], tolerance=0.00002)
    normalized = normalize_vector([3, 4])
    assert normalized == pytest.approx([0.6, 0.8])
    assert l2_norm(normalized) == pytest.approx(1.0)


def test_extreme_finite_inputs_use_stable_norm_cosine_and_normalization():
    huge = [1e308, 1e308]
    assert l2_norm(huge) == pytest.approx(1.4142135623730951e308)
    assert cosine_similarity(huge, [1e308, 1e308]) == pytest.approx(1.0)
    assert cosine_similarity(huge, [1e308, -1e308]) == pytest.approx(0.0)
    normalized = normalize_vector(huge)
    assert normalized == pytest.approx([2 ** -0.5, 2 ** -0.5])


def test_extreme_finite_euclidean_distance_without_intermediate_overflow():
    assert euclidean_distance([1e308, 0.0], [0.0, 0.0]) == pytest.approx(1e308)


def test_unrepresentable_euclidean_distance_is_rejected():
    with pytest.raises(ValueError, match="non-finite result"):
        euclidean_distance([1.7e308], [-1.7e308])


def test_dot_product_scales_extreme_finite_inputs_and_rejects_overflow():
    assert dot_product([1e200], [1e-200]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="non-finite result"):
        dot_product([1e308], [1e308])


def test_unrepresentable_l2_norm_is_rejected():
    with pytest.raises(ValueError, match="L2 norm produced a non-finite result"):
        l2_norm([1.7e308, 1.7e308])


def test_zero_vector_normalization_rejected():
    with pytest.raises(ValueError, match="zero vector"):
        normalize_vector([0, 0])


@pytest.mark.parametrize("tolerance", [-1, float("nan"), float("inf"), "bad"])
def test_unit_detection_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        is_unit_normalized([1], tolerance=tolerance)


def test_pair_metrics_reject_non_vector_inputs():
    with pytest.raises(ValueError, match="one-dimensional"):
        dot_product([[1, 2]], [[1, 2]])
    with pytest.raises(ValueError, match="numeric"):
        dot_product(["bad"], [1])
