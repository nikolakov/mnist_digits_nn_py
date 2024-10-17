import mnist_loader
import cross_entropy_cost
import neural_network


def main():
    training_data, validation_data, test_data = mnist_loader.load_data()
    print(f"Training data: {len(training_data)}")
    print(f"Validation data: {len(validation_data)}")
    print(f"Test data: {len(test_data)}")

    net = neural_network.NeuralNetwork(
        [784, 30, 10], cross_entropy_cost.CrossEntropyCost()
    )
    net.stochastic_gradient_descent(training_data, 30, 10, 0.05, test_data)


if __name__ == "__main__":
    main()
