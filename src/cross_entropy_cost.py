import numpy as np
from cost_interface import CostInterface


class CrossEntropyCost(CostInterface):
    @staticmethod
    def cost(a, y):
        return float(np.sum(np.nan_to_num(-y * np.log(a) - (1 - y) * np.log(1 - a))))

    @staticmethod
    def derivative(z, a, y):
        return a - y
