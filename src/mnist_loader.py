import os
import numpy as np

# Define types for clarity
Image = np.ndarray
VectorLabel = np.ndarray
LabeledDataPoint = tuple[Image, VectorLabel]
LabeledBatch = list[LabeledDataPoint]

# Define the directory containing the data
dir_path = os.path.join(os.path.dirname(__file__), "../data")


def read_images(filename: str) -> list[Image]:
    filepath = os.path.join(dir_path, filename)
    with open(filepath, "rb") as f:
        data = f.read()

    header_size = 16
    image_size = 28 * 28
    all_images_count = (len(data) - header_size) // image_size
    images = []

    for i in range(all_images_count):
        start = header_size + i * image_size
        end = start + image_size
        image = (
            np.frombuffer(data[start:end], dtype=np.uint8).astype(np.float32) / 255.0
        )
        images.append(image)

    return [np.reshape(x, (784, 1)) for x in images]


def read_labels(filename: str) -> list[VectorLabel]:
    filepath = os.path.join(dir_path, filename)
    with open(filepath, "rb") as f:
        data = f.read()

    header_size = 8
    labels = np.frombuffer(data[header_size:], dtype=np.uint8)
    output_vectors = []

    for label in labels:
        output = np.zeros((10, 1), dtype=np.float32)
        output[label] = 1.0
        output_vectors.append(output)

    return output_vectors


def load_data() -> tuple[LabeledBatch, LabeledBatch, LabeledBatch]:
    # Load training and testing data
    training_images = read_images("train-images-idx3-ubyte")
    training_labels = read_labels("train-labels-idx1-ubyte")
    test_images = read_images("t10k-images-idx3-ubyte")
    test_labels = read_labels("t10k-labels-idx1-ubyte")

    # Split into training, validation, and test sets
    training_data = [(training_images[i], training_labels[i]) for i in range(50000)]
    validation_data = [
        (training_images[i], training_labels[i]) for i in range(50000, 60000)
    ]
    test_data = [(test_images[i], test_labels[i]) for i in range(len(test_images))]

    return training_data, validation_data, test_data
