import numpy as np
from datetime import datetime
import statistics as stat
from math_utils import sigmoid, sigmoid_prime


class NeuralNetwork(object):
    def __init__(self, layer_sizes: list[int], cost):
        self.layer_sizes = layer_sizes
        self.weights = [
            np.random.randn(y, x) for x, y in zip(layer_sizes[:-1], layer_sizes[1:])
        ]
        self.biases = [np.random.randn(y, 1) for y in layer_sizes[1:]]
        self.cost = cost

    def forward_propagation(self, input: np.ndarray) -> np.ndarray:
        a = input

        for w, b in zip(self.weights, self.biases):
            a = sigmoid(np.dot(w, a) + b)

        return a

    def stochastic_gradient_descent(
        self, training_data, epochs, mini_batch_size, eta, test_data
    ):
        times = []

        for epoch in range(epochs):
            start_time = datetime.now()

            np.random.shuffle(training_data)
            mini_batches = [
                training_data[k : k + mini_batch_size]
                for k in range(0, len(training_data), mini_batch_size)
            ]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)

            if test_data:
                print(f"Epoch {epoch}: {self.evaluate(test_data)} / {len(test_data)}")

            diff = (datetime.now() - start_time).seconds + (
                datetime.now() - start_time
            ).microseconds / 1000000.0
            print(f"{diff}s")
            times.append(diff)

        print(f"Mean: {stat.mean(times)}s, stdev: {stat.stdev(times)}s")

    def update_mini_batch(self, mini_batch, eta):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        for input, output in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backpropagation(input, output)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]

            self.weights = [
                w - (eta / len(mini_batch)) * nw for w, nw in zip(self.weights, nabla_w)
            ]
            self.biases = [
                b - (eta / len(mini_batch)) * nb for b, nb in zip(self.biases, nabla_b)
            ]

    def backpropagation(self, input, output):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        activations = [input]
        zs = []

        for i in range(len(self.weights)):
            z = np.dot(self.weights[i], activations[i]) + self.biases[i]
            zs.append(z)
            activations.append(sigmoid(z))

        delta = self.cost.derivative(activations[-1], output) * sigmoid_prime(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for l in range(2, len(self.layer_sizes)):
            sp = sigmoid_prime(zs[-l])
            delta = np.dot(self.weights[-l + 1].transpose(), delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l - 1].transpose())

        return (nabla_b, nabla_w)

    def evaluate(self, test_data):
        test_results = [
            (np.argmax(self.forward_propagation(input)), np.argmax(output))
            for (input, output) in test_data
        ]
        return sum(int(x == y) for (x, y) in test_results)
