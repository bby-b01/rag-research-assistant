import math


def dot_product(a: list[float], b: list[float]) -> float:
    if not a or not b:
        raise ValueError("Vector(s) can't be empty")

    if len(a) != len(b):
        raise ValueError("Vectors must have the same dimensions")

    total = 0.0

    for x, y in zip(a, b):
        value = x * y
        total += value
    return total

def magnitude(vector: list[float]) -> float:
    squared_sum = dot_product(vector, vector)
    return math.sqrt(squared_sum)

def normalize(vector: list[float]) -> list[float]:
    length = magnitude(vector)

    if length == 0:
        raise ValueError("Magnitude cannot be zero")

    normalized_vector = []

    for value in vector:
        normalized_value = value/length
        normalized_vector.append(normalized_value)

    return normalized_vector

def cosine_similarity(a: list[float], b: list[float]) -> float:
    product  = dot_product(a, b)
    length_a = magnitude(a)
    length_b = magnitude(b)
    if not length_a or not length_b:
        raise ValueError("Vector magnitudes can't be zero")
    return product/(length_a * length_b)