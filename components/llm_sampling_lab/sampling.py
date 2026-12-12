import math
import random


TOKENS = [
    "language",
    "language.",
    "tool",
    "framework",
    "platform",
    "environment",
    "database",
    "application"
]


LOGITS = [4.5, 3.7, 3.0, 2.7, 2.2, 1.8, 1.2, 0.8]


def softmax(logits, temperature=1.0):
    """Convert logits into probabilities."""

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    scaled = [value / temperature for value in logits]

    max_value = max(scaled)

    exponentials = [
        math.exp(value - max_value)
        for value in scaled
    ]

    total = sum(exponentials)

    return [
        value / total
        for value in exponentials
    ]


def normalize(probabilities):
    total = sum(probabilities)

    if total == 0:
        raise ValueError("No candidate tokens remain.")

    return [value / total for value in probabilities]


def apply_top_k(probabilities, k):
    """Keep only the K highest-probability tokens."""

    if k < 1:
        raise ValueError("K must be at least 1.")

    selected_indices = sorted(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
        reverse=True
    )[:k]

    filtered = [
        probability if index in selected_indices else 0.0
        for index, probability in enumerate(probabilities)
    ]

    return normalize(filtered)


def apply_top_p(probabilities, p):
    """Keep the smallest highest-probability set reaching P."""

    if not 0 < p <= 1:
        raise ValueError("P must be greater than 0 and at most 1.")

    sorted_indices = sorted(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
        reverse=True
    )

    selected_indices = []
    cumulative_probability = 0.0

    for index in sorted_indices:
        selected_indices.append(index)
        cumulative_probability += probabilities[index]

        if cumulative_probability >= p:
            break

    filtered = [
        probability if index in selected_indices else 0.0
        for index, probability in enumerate(probabilities)
    ]

    return normalize(filtered)


def sample_token(tokens, probabilities):
    """Randomly select a token using its probability."""

    return random.choices(
        tokens,
        weights=probabilities,
        k=1
    )[0]