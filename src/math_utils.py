from typing import overload
import numpy as np
from numpy.typing import NDArray


@overload
def sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]: ...


@overload
def sigmoid(x: float) -> float: ...


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@overload
def sigmoid_prime(x: NDArray[np.float32]) -> NDArray[np.float32]: ...


@overload
def sigmoid_prime(x: float) -> float: ...


def sigmoid_prime(x):
    return sigmoid(x) * (1 - sigmoid(x))
