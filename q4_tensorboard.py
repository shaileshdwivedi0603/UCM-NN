# CS5720 Home Assignment 1 - Q4: MNIST with TensorBoard logging
# Shailesh Dhar Dwivedi (700767923)
#
# after running this, start tensorboard with:
#   tensorboard --logdir logs/fit
# and open http://localhost:6006

import datetime
import os

import tensorflow as tf

EPOCHS = 5
tf.random.set_seed(42)

# load MNIST and normalize to 0-1
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# a new folder for every run under logs/fit/ so runs can be compared
log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
# histogram_freq=1 also saves weight histograms each epoch
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

# passing validation data so TensorBoard shows train and val curves together
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    validation_data=(x_test, y_test),
                    callbacks=[tensorboard_callback],
                    verbose=2)

# print a small table too
print(f"\n{'Epoch':<7}{'train_acc':>11}{'val_acc':>11}{'train_loss':>12}{'val_loss':>11}")
h = history.history
for i in range(EPOCHS):
    print(f"{i + 1:<7}{h['accuracy'][i]:>11.4f}{h['val_accuracy'][i]:>11.4f}"
          f"{h['loss'][i]:>12.4f}{h['val_loss'][i]:>11.4f}")

print(f"\nLogs saved in {log_dir}")
print("Run: tensorboard --logdir logs/fit")
