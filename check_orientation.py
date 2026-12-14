
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

dataset = tfds.load(
    "emnist/letters",
    split="train",
    as_supervised=True,
    data_dir="dataset/tfds"
)

for image, label in dataset.take(1):
    image = image.numpy().squeeze()

    images = [
        image,
        image.T,
        image.T[:, ::-1],
        image.T[::-1, :]
    ]

    titles = [
        "Original",
        "Transpose",
        "Transpose + Horizontal Flip",
        "Transpose + Vertical Flip"
    ]

    plt.figure(figsize=(12, 4))

    for i in range(4):
        plt.subplot(1, 4, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(titles[i])
        plt.axis("off")

    plt.show()
