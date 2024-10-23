import numpy as np
from math_utils import sigmoid_prime


class QuadraticCost(object):
    @staticmethod
    def cost(a, y):
        diff = a - y
        return 0.5 * np.dot(diff, diff)

    @staticmethod
    def derivative(z, a, y):
        return (a - y) * sigmoid_prime(z)
