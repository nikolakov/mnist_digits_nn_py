from typing import overload
import numpy as np


@overload
def sigmoid(x: np.ndarray) -> np.ndarray: ...


@overload
def sigmoid(x: float) -> float: ...


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@overload
def sigmoid_prime(x: np.ndarray) -> np.ndarray: ...


@overload
def sigmoid_prime(x: float) -> float: ...


def sigmoid_prime(x):
    return sigmoid(x) * (1 - sigmoid(x))
