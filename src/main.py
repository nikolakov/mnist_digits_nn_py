import mnist_loader


def main():
    training_data, validation_data, test_data = mnist_loader.load_data()
    print(f"Training data: {len(training_data)}")
    print(f"Validation data: {len(validation_data)}")
    print(f"Test data: {len(test_data)}")


if __name__ == "__main__":
    main()
