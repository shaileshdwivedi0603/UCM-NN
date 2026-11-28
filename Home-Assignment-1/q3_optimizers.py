# CS5720 Home Assignment 1 - Q3: MNIST with Adam vs SGD
# Shailesh Dhar Dwivedi (700767923)
#
# The optimizer decides how the model's weights get updated during training.
# Here I train the same neural network twice on the MNIST digits dataset, once
# with Adam and once with plain SGD, and compare how fast and how well each one
# learns by plotting their training and validation accuracy.

import os

import matplotlib
# Save plots straight to a file instead of popping up a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

EPOCHS = 5  # one epoch = the model sees all 60,000 training images once
os.makedirs("outputs", exist_ok=True)

# Fixing the seed so both runs start from comparable random weights and the
# results are repeatable.
tf.random.set_seed(42)

# ---- Step 1: load the MNIST dataset ----
# MNIST has 70,000 grayscale images of handwritten digits (0-9), each 28x28
# pixels. Keras already splits it into 60,000 training and 10,000 test images.
# It gets downloaded automatically the first time the script runs.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Pixel values go from 0 (black) to 255 (white). Dividing by 255 scales them to
# 0-1. Training works much better with small inputs like this.
x_train, x_test = x_train / 255.0, x_test / 255.0
print(f"Train: {x_train.shape}, Test: {x_test.shape}")


def build_model():
    # I build a brand new model for each optimizer so the second run doesn't
    # continue from the weights the first run already learned. The layers are
    # the same both times, so the optimizer is the only thing that changes.
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        # Flatten turns each 28x28 image into a single row of 784 numbers so a
        # Dense layer can take it as input.
        tf.keras.layers.Flatten(),
        # Hidden layer with 128 neurons. ReLU sets negative values to 0, which
        # lets the network learn non-linear patterns.
        tf.keras.layers.Dense(128, activation="relu"),
        # Dropout randomly switches off 20% of the neurons on each training step,
        # so the model can't rely too much on any single neuron. This helps
        # prevent overfitting.
        tf.keras.layers.Dropout(0.2),
        # Output layer: 10 neurons, one per digit. Softmax turns the outputs into
        # probabilities that add up to 1, and the highest one is the prediction.
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


# ---- Step 2: train one model with Adam and one with SGD ----
# Adam: adjusts the learning rate separately for each weight and uses momentum
#       (it remembers the direction of past updates). It usually learns quickly.
#       Default learning rate is 0.001.
# SGD:  plain stochastic gradient descent. Every weight moves by the same fixed
#       learning rate times its gradient. It's simpler and usually slower.
#       Default learning rate is 0.01.
optimizers = {
    "Adam": tf.keras.optimizers.Adam(),
    "SGD": tf.keras.optimizers.SGD(),
}

histories = {}  # stores the accuracy for every epoch of each run, for plotting
for name, optimizer in optimizers.items():
    print(f"\nTraining with {name}")
    model = build_model()

    # compile sets up how the model learns:
    # - optimizer: Adam or SGD, depending on the loop
    # - loss: the labels are plain numbers (like 7), not one-hot vectors, so I use
    #   the "sparse" version of categorical cross-entropy
    # - metrics: also track accuracy, because that's what we want to compare
    model.compile(optimizer=optimizer,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # fit trains the model. Passing the test set as validation_data means the
    # model is also checked on images it never trained on after every epoch, which
    # gives the validation accuracy. verbose=2 prints one line per epoch.
    history = model.fit(x_train, y_train,
                        epochs=EPOCHS,
                        validation_data=(x_test, y_test),
                        verbose=2)

    # history.history is a dictionary with lists like accuracy and val_accuracy
    # (one value per epoch)
    histories[name] = history.history

# ---- Step 3: compare the accuracy trends ----
# First print the final numbers for a quick comparison
print(f"\nAccuracy after {EPOCHS} epochs:")
for name, h in histories.items():
    print(f"  {name:<5} train = {h['accuracy'][-1]:.4f}, val = {h['val_accuracy'][-1]:.4f}")

# Then plot them side by side: training accuracy on the left and validation
# accuracy on the right. sharey=True gives both plots the same y-axis scale so
# they're fair to compare.
epochs_range = range(1, EPOCHS + 1)
fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# One line per optimizer on each plot
for name, h in histories.items():
    ax_train.plot(epochs_range, h["accuracy"], marker="o", label=name)
    ax_val.plot(epochs_range, h["val_accuracy"], marker="o", label=name)

# Titles, axis labels, a light grid and legends for both plots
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

# Save the figure as a PNG in the outputs folder
plot_path = os.path.join("outputs", "q3_adam_vs_sgd.png")
fig.savefig(plot_path, dpi=120)
print(f"\nSaved plot to {plot_path}")
