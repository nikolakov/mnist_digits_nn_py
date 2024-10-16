import numpy as np


class QuadraticCost(object):
    def __init__(self) -> None:
        pass

    def cost(self, activations, expected):
        diff = expected - activations
        return 0.5 * np.dot(diff, diff)

    def derivative(self, activations, expected):
        return activations - expected
