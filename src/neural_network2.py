import random
import json
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from cost_interface import CostInterface
from cross_entropy_cost import CrossEntropyCost
from math_utils import sigmoid, sigmoid_prime

# Define types for clarity
Image = NDArray[np.float32]
VectorLabel = NDArray[np.float32]
LabeledDataPoint = tuple[Image, VectorLabel]
LabeledBatch = list[LabeledDataPoint]


class NeuralNetwork(object):
    num_layers: int
    sizes: list[int]
    biases: list[NDArray[np.float32]]
    weights: list[NDArray[np.float32]]
    cost: type[CostInterface]

    def __init__(
        self, sizes: list[int], cost: type[CostInterface] = CrossEntropyCost
    ) -> None:
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.initialize_weights_and_biases()
        self.cost = cost

    def initialize_weights_and_biases(self):
        self.biases = [np.zeros((y, 1), dtype=np.float32) for y in self.sizes[1:]]
        self.weights = [
            (np.random.randn(y, x) / np.sqrt(x)).astype(np.float32)
            for x, y in zip(self.sizes[:-1], self.sizes[1:])
        ]

    def forward_propagation(self, input: Image) -> NDArray[np.float32]:
        a = input
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(
        self,
        training_data: LabeledBatch,
        epochs: int,
        mini_batch_size: int,
        eta: float,
        lmbda=0.0,
        evaluation_data: Optional[LabeledBatch] = None,
        monitor_evaluation_cost: bool = False,
        monitor_evaluation_accuracy: bool = False,
        monitor_training_cost: bool = False,
        monitor_training_accuracy: bool = False,
    ) -> tuple[list[float], list[int], list[float], list[int]]:
        evaluation_cost: list[float] = []
        evaluation_accuracy: list[int] = []
        training_cost: list[float] = []
        training_accuracy: list[int] = []

        if evaluation_data == None:
            evaluation_data = []

        for i in range(epochs):
            random.shuffle(training_data)

            mini_batches = [
                training_data[k : k + mini_batch_size]
                for k in range(0, len(training_data), mini_batch_size)
            ]

            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta, lmbda, len(training_data))

            print(f"Epoch {i} training complete")

            if monitor_training_cost:
                cost = self.total_cost(training_data, lmbda)
                training_cost.append(cost)
                print(f"Cost on training data: {cost}")

            if monitor_training_accuracy:
                accuracy = self.accuracy(training_data, convert=True)
                training_accuracy.append(accuracy)
                print(f"Accuracy on training data: {accuracy} / {len(training_data)}")

            if monitor_evaluation_cost:
                cost = self.total_cost(evaluation_data, lmbda)
                evaluation_cost.append(cost)
                print(f"Cost on evaluation data: {cost}")

            if monitor_evaluation_accuracy:
                accuracy = self.accuracy(evaluation_data, convert=True)
                evaluation_accuracy.append(accuracy)
                print(
                    f"Accuracy on evaluation data: {accuracy} / {len(evaluation_data)}"
                )

        return evaluation_cost, evaluation_accuracy, training_cost, training_accuracy

    def update_mini_batch(
        self, mini_batch: LabeledBatch, eta: float, lmbda: float, n: int
    ) -> None:
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backpropagation(x, y)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]

        self.weights = [
            (1 - eta * (lmbda / n)) * w - (eta / len(mini_batch)) * nw
            for w, nw in zip(self.weights, nabla_w)
        ]
        self.biases = [
            b - (eta / len(mini_batch)) * nb for b, nb in zip(self.biases, nabla_b)
        ]

    def backpropagation(
        self, input: Image, output: VectorLabel
    ) -> tuple[list[NDArray[np.float32]], list[NDArray[np.float32]]]:
        nabla_b = [np.zeros(b.shape, dtype=np.float32) for b in self.biases]
        nabla_w = [np.zeros(w.shape, dtype=np.float32) for w in self.weights]

        activations = [input]
        zs = []

        for i in range(len(self.weights)):
            z = np.dot(self.weights[i], activations[i]) + self.biases[i]
            zs.append(z)
            activations.append(sigmoid(z))

        delta = self.cost.derivative(zs[-1], activations[-1], output)
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for l in range(2, len(self.sizes)):
            sp = sigmoid_prime(zs[-l])
            delta = np.dot(self.weights[-l + 1].transpose(), delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l - 1].transpose())

        return nabla_b, nabla_w

    def total_cost(
        self, data: LabeledBatch, lmbda: float, convert: bool = False
    ) -> float:
        cost: float = 0.0
        for x, y in data:
            a = self.forward_propagation(x)
            if convert:
                y = vectorized_result(y)
            cost += self.cost.cost(a, y) / len(data)
        cost += (
            0.5
            * (lmbda / len(data))
            * sum(float(np.linalg.norm(w)) ** 2 for w in self.weights)
        )
        return cost

    def accuracy(self, data: LabeledBatch, convert: bool = False) -> int:
        if convert:
            results = [
                (np.argmax(self.forward_propagation(x)), np.argmax(y))
                for (x, y) in data
            ]
        else:
            results = [(np.argmax(self.forward_propagation(x)), y) for (x, y) in data]
        return sum(int(x == y) for (x, y) in results)

    def save(self, filename: str) -> None:
        data = {
            "sizes": self.sizes,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "cost": str(self.cost.__name__),
        }

        f = open(filename, "w")
        json.dump(data, f)
        f.close()


def vectorized_result(j) -> NDArray[np.float32]:
    e = np.zeros((10, 1), dtype=np.float32)
    e[j] = 1.0
    return e
