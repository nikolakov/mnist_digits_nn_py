import numpy as np

def get_data():
    return np.random.rand(10)

def main():
    data = get_data()
    print(data)

if __name__ == '__main__':
    main()