# CS5720 Home Assignment 1 - Q4: MNIST with TensorBoard logging
# Shailesh Dhar Dwivedi (700767923)
#
# TensorBoard is TensorFlow's tool for visualizing training. While the model
# trains, a callback writes the loss and accuracy of every epoch to log files.
# TensorBoard then reads those files and shows them as interactive graphs in
# the browser.
#
# After running this script, start TensorBoard with:
#   tensorboard --logdir logs/fit
# then open http://localhost:6006 and go to the Scalars tab.

import datetime
import os

import tensorflow as tf

EPOCHS = 5  # the assignment asks for 5 epochs
tf.random.set_seed(42)  # makes the results repeatable

# ---- Step 1: load and preprocess MNIST ----
# 60,000 training and 10,000 test images of handwritten digits, each 28x28.
# Scaling the pixel values from 0-255 down to 0-1 helps the model train better.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# ---- Step 2: build a simple neural network ----
# Same structure as in Q3:
#   Flatten - turns the 28x28 image into a row of 784 numbers
#   Dense(128, relu) - hidden layer that learns the patterns
#   Dropout(0.2) - randomly turns off 20% of neurons while training to reduce overfitting
#   Dense(10, softmax) - gives a probability for each of the 10 digits
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation="softmax"),
])

# Adam optimizer, sparse cross-entropy because the labels are plain integers
# 0-9, and accuracy as the metric to track.
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# Prints a table of the layers and how many weights (parameters) each one has
model.summary()

# ---- Set up TensorBoard logging ----
# Every run gets its own folder under logs/fit/, named with the current date and
# time (for example logs/fit/20261128-100442). That way new runs don't overwrite
# old ones, and TensorBoard can show several runs together for comparison.
log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))

# The TensorBoard callback runs automatically during training and writes the
# loss and accuracy to log_dir after every epoch.
# histogram_freq=1 also saves histograms of the weights every epoch, which show
# up in the Histograms tab and show how the weights change while training.
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

# ---- Train the model with logging turned on ----
# validation_data checks the model on the test images after each epoch.
# Because of that, TensorBoard gets both "train" and "validation" curves and
# can draw them on the same graph. That's what you need to spot overfitting.
# The callback goes in the callbacks list so Keras calls it during training.
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    validation_data=(x_test, y_test),
                    callbacks=[tensorboard_callback],
                    verbose=2)

# ---- Print the numbers per epoch ----
# TensorBoard already shows these as graphs, but a small table in the terminal is
# handy for checking the trend quickly and for the README.
print(f"\n{'Epoch':<7}{'train_acc':>11}{'val_acc':>11}{'train_loss':>12}{'val_loss':>11}")
h = history.history
for i in range(EPOCHS):
    print(f"{i + 1:<7}{h['accuracy'][i]:>11.4f}{h['val_accuracy'][i]:>11.4f}"
          f"{h['loss'][i]:>12.4f}{h['val_loss'][i]:>11.4f}")

# ---- Step 3: how to open TensorBoard ----
# Shows where the logs were saved and the command to launch TensorBoard
print(f"\nLogs saved in {log_dir}")
print("Run: tensorboard --logdir logs/fit")
