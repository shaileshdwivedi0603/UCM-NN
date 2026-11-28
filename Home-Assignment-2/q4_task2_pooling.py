# CS5720 Home Assignment 2 - Q4 Task 2: Max pooling and average pooling
# Shailesh Dhar Dwivedi (700767923)
#
# Pooling shrinks a feature map by summarising small regions of it. Here I make
# a random 4x4 "image" and apply 2x2 max pooling and 2x2 average pooling with
# Keras. Each one turns the 4x4 input into a 2x2 output.

import tensorflow as tf

tf.random.set_seed(42)  # same random matrix every run

# ---- Create a random 4x4 input image ----
# I use whole numbers from 0 to 9 so it's easy to check the pooled values by hand.
# Keras pooling layers expect (batch, height, width, channels), so the shape is
# (1, 4, 4, 1): one image, 4x4 pixels, one channel.
matrix = tf.random.uniform((1, 4, 4, 1), minval=0, maxval=10, dtype=tf.int32)
matrix = tf.cast(matrix, tf.float32)  # pooling layers work on floats

# ---- 2x2 max pooling ----
# The 4x4 matrix is split into four 2x2 blocks (strides default to the pool size,
# so the blocks don't overlap), and each block is replaced by its LARGEST value.
# This keeps the strongest response in each region.
max_pool = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))
max_pooled = max_pool(matrix)

# ---- 2x2 average pooling ----
# Same four 2x2 blocks, but each one is replaced by the AVERAGE of its four
# values. This gives a smoother summary of each region.
avg_pool = tf.keras.layers.AveragePooling2D(pool_size=(2, 2))
avg_pooled = avg_pool(matrix)

# ---- Print the results ----
# .squeeze() removes the batch and channel dimensions so the matrices print as plain 2-D grids
print("Original 4x4 matrix:")
print(matrix.numpy().squeeze())
print("\nMax pooled (2x2):")
print(max_pooled.numpy().squeeze())
print("\nAverage pooled (2x2):")
print(avg_pooled.numpy().squeeze())
