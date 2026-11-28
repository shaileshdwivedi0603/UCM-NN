# CS5720 Home Assignment 2 - Q5 Task 2: Residual block and a small ResNet
# Shailesh Dhar Dwivedi (700767923)
#
# Here I write a residual block function and use two of them to build a small
# ResNet-style model, then print its summary.
#
# The idea behind ResNet: very deep networks are hard to train because the
# gradient gets weaker and weaker as it is passed back through many layers. A
# residual block adds a "skip connection" that sends its input straight to its
# output. That way the layers only need to learn what to change about the input
# (the residual), and the gradient always has a short path back through the
# addition.

import tensorflow as tf
from tensorflow.keras import layers

# This version uses small 32x32 colour images (like CIFAR-10) with 10 classes.
# The assignment has no pooling before the Flatten layer, so a 224x224 input
# would leave a huge feature map, and the Dense layer alone would need about
# 100 million weights. 32x32 keeps the model a sensible size.
INPUT_SHAPE = (32, 32, 3)
NUM_CLASSES = 10


def residual_block(input_tensor, filters):
    # First conv layer: 3x3, with ReLU.
    # padding="same" keeps the height and width unchanged, which is needed
    # because the output has to be added to the input later on.
    x = layers.Conv2D(filters, kernel_size=(3, 3), padding="same", activation="relu")(input_tensor)

    # Second conv layer: also 3x3, but its ReLU is applied after the skip
    # connection is added (the assignment says to add the input before activation)
    x = layers.Conv2D(filters, kernel_size=(3, 3), padding="same")(x)

    # Skip connection: add the original input back onto the conv output.
    # The shapes have to match exactly, which is why both convs use the same
    # number of filters as the input has channels (64).
    x = layers.Add()([x, input_tensor])

    # Now apply the ReLU for the second layer
    return layers.Activation("relu")(x)


# The skip connections mean the model isn't a simple stack of layers, so I use
# the functional API (passing tensors from layer to layer) instead of Sequential.
inputs = layers.Input(shape=INPUT_SHAPE)

# Initial conv layer: 64 filters of 7x7 with stride 2, so 32x32 becomes 16x16.
# It gives the residual blocks 64 channels, which is what they need for the addition.
x = layers.Conv2D(64, kernel_size=(7, 7), strides=2, padding="same", activation="relu")(inputs)

# Two residual blocks, each with 64 filters
x = residual_block(x, 64)
x = residual_block(x, 64)

# Classifier: flatten the 16x16x64 feature maps, one hidden Dense layer, then
# softmax over the 10 classes
x = layers.Flatten()(x)
x = layers.Dense(128, activation="relu")(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs, name="ResNet_like")

# The summary has a "Connected to" column, which shows the Add layers taking
# two inputs. That's the skip connection.
model.summary()
