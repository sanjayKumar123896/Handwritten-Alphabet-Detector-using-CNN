
# ==========================================
# HANDWRITTEN ALPHABET DETECTOR USING CNN
# ==========================================

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import os

# Step 1: Load EMNIST Letters Dataset

print("Loading EMNIST dataset...")

(train_data, test_data), info = tfds.load(
    'emnist/letters',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True,
    data_dir='dataset/tfds'
)

print("Dataset loaded successfully!")

# Step 2: Data Preprocessing

def preprocess(image, label):

    # Normalize pixel values
    image = tf.cast(image, tf.float32) / 255.0

    # Convert labels from 1-26 to 0-25
    label = tf.cast(label, tf.int32) - 1

    return image, label


train_data = train_data.map(
    preprocess,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_data = test_data.map(
    preprocess,
    num_parallel_calls=tf.data.AUTOTUNE
)

# Step 3: Prepare Dataset

train_data = train_data.cache().shuffle(10000).batch(128).prefetch(
    tf.data.AUTOTUNE
)

test_data = test_data.cache().batch(128).prefetch(
    tf.data.AUTOTUNE
)

print("Preprocessing completed!")

# Step 4: Build CNN Model

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(26, activation='softmax')

])

# Step 5: Compile Model

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("CNN model created successfully!")

# Step 6: Train Model

history = model.fit(
    train_data,
    epochs=5,
    validation_data=test_data
)
import matplotlib.pyplot as plt

# Training Accuracy Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], marker='o')
plt.title('CNN Training Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.grid(True)
plt.savefig('training_accuracy.png')
plt.show()

# Training Loss Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], marker='o')
plt.title('CNN Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True)
plt.savefig('training_loss.png')
plt.show()

# Validation Accuracy Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history['val_accuracy'], marker='o')

plt.title('CNN Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.grid(True)

plt.savefig('validation_accuracy.png')
plt.show()

# Validation Loss Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history['val_loss'], marker='o')

plt.title('CNN Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Validation Loss')
plt.grid(True)

plt.savefig('validation_loss.png')
plt.show()

# Step 7: Evaluate Model

loss, accuracy = model.evaluate(test_data)

print("Test Accuracy:", accuracy * 100, "%")

# Step 8: Save Model

os.makedirs("model", exist_ok=True)

model.save("model/alphabet_cnn.keras")

print("Model saved successfully!")
