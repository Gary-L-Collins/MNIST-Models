"""
Reading and loading in data
"""

import numpy as np
import struct
from pathlib import Path


def read_mnist_labels(path) -> np.array:
    with open(path, 'rb') as fp:
        # header
        magic, num = struct.unpack(">II", fp.read(8))
        labels = np.frombuffer(fp.read(), dtype=np.uint8)

    return labels, num

def read_mnist_images(path: Path) -> np.array:
    with open(path, 'rb') as fp:
        # header
        magic, num, m, n = struct.unpack(">IIII", fp.read(16))
        images = np.frombuffer(fp.read(), dtype=np.uint8)

    images = images.reshape(num, m, n)
    return images, num, m, n

def main():
    # for testing code. only read test labels
    labels, num = read_mnist_labels(Path("./data/t10k-labels.idx1-ubyte"))
    images, _, m, n = read_mnist_images(Path("./data/t10k-images.idx3-ubyte"))

    indx = np.random.randint(0, num, 9)
    labels = labels[indx]
    images = images[indx, :, :]

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3)
    for i in range(3):
        for j in range(3):
            ax[i,j].imshow(images[i*3 + j])
            ax[i,j].set_title(str(labels[i * 3 + j]))
            ax[i,j].set_xticks([])
            ax[i, j].set_yticks([])

    plt.show()


if __name__ == "__main__":
    main()