"""Validated vector metrics and normalization helpers for embedding experiments.

Inputs are one-dimensional, non-empty arrays of finite numeric values. Pairwise
metrics require equal dimensions and do not assume that embeddings are normalized.
"""

import logging
import math
import time

import numpy as np


logger = logging.getLogger(__name__)


def _validated_vector(vector, name="vector"):
    """Return a finite one-dimensional float array, with a consistent error."""
    logger.debug("your vector: %s, type: %s", vector, type(vector).__name__)
    try:
        result = np.asarray(vector, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        logger.error("Vector validation failed for %s: values must be numeric", name)
        raise ValueError("{} must contain numeric values.".format(name)) from exc
    if result.ndim != 1:
        logger.error("Vector validation failed for %s: expected one dimension", name)
        raise ValueError("Vectors must be one-dimensional.")
    if result.size == 0:
        logger.error("Vector validation failed for %s: empty vector", name)
        raise ValueError("Vectors must not be empty.")
    if not np.isfinite(result).all():
        logger.error("Vector validation failed for %s: non-finite value", name)
        raise ValueError("Vectors must contain only finite values.")
    return result


def _validated_pair(vector_a, vector_b, metric):
    left = _validated_vector(vector_a, "first vector")
    right = _validated_vector(vector_b, "second vector")
    if left.size != right.size:
        logger.error("%s validation failed: dimensions %d and %d differ", metric, left.size, right.size)
        raise ValueError("Vectors must have matching dimensions.")
    return left, right


def _calculate(metric, vector_a, vector_b, calculation):
    started = time.perf_counter()
    logger.info("Metric calculation started: metric=%s", metric)
    try:
        left, right = _validated_pair(vector_a, vector_b, metric)
        logger.info("Calculating metric=%s dimensions=%d", metric, left.size)
        value = float(calculation(left, right))
        if not math.isfinite(value):
            raise ValueError("{} produced a non-finite result.".format(metric.replace("_", " ").capitalize()))
    except (TypeError, ValueError, FloatingPointError) as exc:
        logger.error("Metric calculation failed: metric=%s error=%s", metric, exc)
        raise
    except OverflowError as exc:
        message = "{} produced a non-finite result.".format(metric.replace("_", " ").capitalize())
        logger.error("Metric calculation failed: metric=%s error=%s", metric, message)
        raise ValueError(message) from exc
    logger.info(
        "Metric calculation completed: metric=%s dimensions=%d latency=%.6fs",
        metric, left.size, time.perf_counter() - started,
    )
    return value


def _cosine_value(left, right):
    left_scale = float(np.max(np.abs(left)))
    right_scale = float(np.max(np.abs(right)))
    if left_scale == 0 or right_scale == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")
    left_scaled = left / left_scale
    right_scaled = right / right_scale
    left_direction = left_scaled / math.hypot(*left_scaled)
    right_direction = right_scaled / math.hypot(*right_scaled)
    return np.clip(np.dot(left_direction, right_direction), -1.0, 1.0)


def cosine_similarity(vector_a, vector_b):
    """Return cosine similarity in [-1, 1]. Zero vectors are undefined.

    Cosine measures direction and is independent of vector scale. Both inputs
    must be finite, non-empty vectors of the same dimension.
    """
    return _calculate("cosine_similarity", vector_a, vector_b, _cosine_value)


def cosine_distance(vector_a, vector_b):
    """Return 1 minus cosine similarity; lower means more similar.

    As with cosine similarity, a zero input is undefined and raises ValueError.
    """
    return _calculate("cosine_distance", vector_a, vector_b,
                      lambda left, right: 1.0 - _cosine_value(left, right))


def euclidean_distance(vector_a, vector_b):
    """Return L2 straight-line distance; zero vectors are supported."""
    def calculate(left, right):
        differences = [float(a) - float(b) for a, b in zip(left, right)]
        return math.hypot(*differences)

    return _calculate("euclidean_distance", vector_a, vector_b, calculate)


def manhattan_distance(vector_a, vector_b):
    """Return L1 distance, the sum of absolute coordinate differences."""
    return _calculate("manhattan_distance", vector_a, vector_b,
                      lambda left, right: np.sum(np.abs(left - right)))


def dot_product(vector_a, vector_b):
    """Return the scalar dot product; it depends on direction and magnitudes."""
    def calculate(left, right):
        left_scale = float(np.max(np.abs(left)))
        right_scale = float(np.max(np.abs(right)))
        if left_scale == 0 or right_scale == 0:
            return 0.0
        scaled_sum = math.fsum(
            float(a / left_scale) * float(b / right_scale)
            for a, b in zip(left, right)
        )
        if scaled_sum == 0:
            return 0.0
        left_mantissa, left_exponent = math.frexp(left_scale)
        right_mantissa, right_exponent = math.frexp(right_scale)
        try:
            return math.ldexp(
                scaled_sum * left_mantissa * right_mantissa,
                left_exponent + right_exponent,
            )
        except OverflowError as exc:
            raise ValueError("Dot product produced a non-finite result.") from exc

    return _calculate("dot_product", vector_a, vector_b, calculate)


def l2_norm(vector):
    """Return the Euclidean (L2) norm of a finite, non-empty vector."""
    values = _validated_vector(vector)
    norm = math.hypot(*values)
    if not math.isfinite(norm):
        raise ValueError("L2 norm produced a non-finite result.")
    logger.info("Vector L2 norm calculated: dimensions=%d norm=%.6g", values.size, norm)
    return norm


def is_unit_normalized(vector, tolerance=1e-6):
    """Return whether L2 norm is within ``tolerance`` of 1.

    Zero vectors are valid inputs and return False. Tolerance must be finite
    and non-negative; it is absolute distance from unit norm.
    """
    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("tolerance must be a finite non-negative number.") from exc
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite non-negative number.")
    return abs(l2_norm(vector) - 1.0) <= tolerance


def normalize_vector(vector):
    """Return an L2-unit copy of a finite vector; reject the zero vector."""
    values = _validated_vector(vector)
    scale = float(np.max(np.abs(values)))
    if scale == 0:
        raise ValueError("Cannot normalize a zero vector.")
    scaled = values / scale
    norm = math.hypot(*scaled)
    return (scaled / norm).astype(float).tolist()
