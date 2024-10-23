from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray


class CostInterface(ABC):
    @staticmethod
    @abstractmethod
    def cost(a: NDArray[np.float32], y: NDArray[np.float32]) -> float:
        pass

    @staticmethod
    @abstractmethod
    def derivative(
        z: NDArray[np.float32], a: NDArray[np.float32], y: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        pass
