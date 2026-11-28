# CS5720 Home Assignment 2 - Q5 Task 1: Simplified AlexNet
# Shailesh Dhar Dwivedi (700767923)
#
# Here I build the simplified AlexNet from the assignment with Keras and print
# its summary. AlexNet won the ImageNet competition in 2012 and was one of the
# first deep CNNs to show how much convolutional networks could do.

import tensorflow as tf
from tensorflow.keras import layers

# AlexNet was designed for 227x227 colour images (3 channels: R, G, B).
# The output layer has 10 classes, as the assignment asks.
INPUT_SHAPE = (227, 227, 3)
NUM_CLASSES = 10

model = tf.keras.Sequential(name="AlexNet")
model.add(layers.Input(shape=INPUT_SHAPE))

# --- Convolution block 1 ---
# 96 large 11x11 filters with stride 4. The big stride shrinks the image fast
# (227 -> 55) so the later layers are cheaper to compute.
model.add(layers.Conv2D(96, kernel_size=(11, 11), strides=4, activation="relu"))
# 3x3 pooling with stride 2: the windows overlap a bit, like in the original paper (55 -> 27)
model.add(layers.MaxPooling2D(pool_size=(3, 3), strides=2))

# --- Convolution block 2 ---
# 256 filters of 5x5. The assignment doesn't give padding for the later conv
# layers, so I used padding="same" as in the original AlexNet. It keeps the size
# the same (27 -> 27), so the image doesn't shrink too much before the pooling.
model.add(layers.Conv2D(256, kernel_size=(5, 5), padding="same", activation="relu"))
model.add(layers.MaxPooling2D(pool_size=(3, 3), strides=2))  # 27 -> 13

# --- Convolution block 3: three 3x3 conv layers in a row, no pooling between them ---
# These learn more complex features (shapes and parts of objects) from the
# simpler edges and textures found by the earlier layers.
model.add(layers.Conv2D(384, kernel_size=(3, 3), padding="same", activation="relu"))
model.add(layers.Conv2D(384, kernel_size=(3, 3), padding="same", activation="relu"))
model.add(layers.Conv2D(256, kernel_size=(3, 3), padding="same", activation="relu"))
model.add(layers.MaxPooling2D(pool_size=(3, 3), strides=2))  # 13 -> 6

# --- Classifier ---
# Flatten turns the 6x6x256 feature maps into one long vector (9216 numbers)
model.add(layers.Flatten())
# Two big fully connected layers. Most of AlexNet's parameters are in these.
# Dropout(0.5) randomly turns off half the neurons on each training step. With
# this many parameters the model would overfit badly without it.
model.add(layers.Dense(4096, activation="relu"))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(4096, activation="relu"))
model.add(layers.Dropout(0.5))
# Output layer: softmax gives a probability for each of the 10 classes
model.add(layers.Dense(NUM_CLASSES, activation="softmax"))

# Print every layer with its output shape and number of parameters
model.summary()
