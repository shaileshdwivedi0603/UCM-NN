# CS5720 Home Assignment 1 - Q3: MNIST with Adam vs SGD
# Shailesh Dhar Dwivedi (700767923)

import os

import matplotlib
matplotlib.use("Agg")  # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt
import tensorflow as tf

EPOCHS = 5
os.makedirs("outputs", exist_ok=True)
tf.random.set_seed(42)

# load MNIST and scale pixels from 0-255 down to 0-1
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
print(f"Train: {x_train.shape}, Test: {x_test.shape}")


def build_model():
    # same small network for both runs so only the optimizer is different
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


# Adam (lr 0.001 by default) vs plain SGD (lr 0.01 by default)
optimizers = {
    "Adam": tf.keras.optimizers.Adam(),
    "SGD": tf.keras.optimizers.SGD(),
}

histories = {}
for name, optimizer in optimizers.items():
    print(f"\nTraining with {name}")
    model = build_model()
    # labels are plain ints 0-9, so sparse version of cross-entropy
    model.compile(optimizer=optimizer,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(x_train, y_train,
                        epochs=EPOCHS,
                        validation_data=(x_test, y_test),
                        verbose=2)
    histories[name] = history.history

print(f"\nAccuracy after {EPOCHS} epochs:")
for name, h in histories.items():
    print(f"  {name:<5} train = {h['accuracy'][-1]:.4f}, val = {h['val_accuracy'][-1]:.4f}")

# training accuracy on the left, validation on the right
epochs_range = range(1, EPOCHS + 1)
fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for name, h in histories.items():
    ax_train.plot(epochs_range, h["accuracy"], marker="o", label=name)
    ax_val.plot(epochs_range, h["val_accuracy"], marker="o", label=name)

ax_train.set_title("Training accuracy")
ax_val.set_title("Validation accuracy")
for ax in (ax_train, ax_val):
    ax.set_xlabel("Epoch")
    ax.set_xticks(list(epochs_range))
    ax.grid(alpha=0.3)
    ax.legend()
ax_train.set_ylabel("Accuracy")
fig.suptitle("Adam vs. SGD on MNIST")
fig.tight_layout()

plot_path = os.path.join("outputs", "q3_adam_vs_sgd.png")
fig.savefig(plot_path, dpi=120)
print(f"\nSaved plot to {plot_path}")
