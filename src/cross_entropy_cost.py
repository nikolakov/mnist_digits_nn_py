import numpy as np


class CrossEntropyCost(object):
    def __init__(self) -> None:
        pass

    def cost(self, a, y):
        sum = 0
        for i in range(len(a)):
            sum += -1 * (y[i] * np.log(a[i]) + (1 - y[i]) * np.log(1 - a[i]))
        return sum

    def derivative(self, a, y):
        return (a - y) / a * (1 - a)
