
import tensorflow_datasets as tfds
import numpy as np

dataset = tfds.load(
    "emnist/letters",
    split="train",
    as_supervised=True,
    data_dir="dataset/tfds"
)

for image, label in dataset.take(5):
    img = image.numpy().squeeze()

    print("\nLabel:", chr(int(label.numpy()) + 64))
    print("Image shape:", img.shape)
    print("Minimum pixel:", np.min(img))
    print("Maximum pixel:", np.max(img))
    print("Image preview:")

    for row in img[::2, ::2]:
        print("".join("#" if pixel < 128 else "." for pixel in row))

    print("-" * 30)
