import mnist_loader
from neural_network2 import NeuralNetwork


def main():
    training_data, validation_data, test_data = mnist_loader.load_data()
    print(f"Training data: {len(training_data)}")
    print(f"Validation data: {len(validation_data)}")
    print(f"Test data: {len(test_data)}")

    net = NeuralNetwork([784, 100, 100, 10])
    net.SGD(training_data, 30, 10, 0.1, 10, validation_data, True, True, True, True)
    net.save("model.json")


if __name__ == "__main__":
    main()
