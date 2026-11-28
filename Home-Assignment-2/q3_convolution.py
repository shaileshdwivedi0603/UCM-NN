# CS5720 Home Assignment 2 - Q3: Convolution with different stride and padding
# Shailesh Dhar Dwivedi (700767923)
#
# Here I run the same 3x3 kernel over a 5x5 input four times, with every
# combination of stride (1 or 2) and padding ('VALID' or 'SAME'), and print the
# output feature map for each case. I also wrote a small NumPy version of
# convolution to check that TensorFlow's VALID results match what I get by hand.

import numpy as np
import tensorflow as tf

# ---- Step 1: the 5x5 input matrix (the numbers 1 to 25, row by row) ----
input_matrix = np.array([[1, 2, 3, 4, 5],
                         [6, 7, 8, 9, 10],
                         [11, 12, 13, 14, 15],
                         [16, 17, 18, 19, 20],
                         [21, 22, 23, 24, 25]], dtype=np.float32)

# ---- Step 2: the 3x3 kernel ----
# This is the Laplacian kernel. It compares each pixel with its four neighbours
# (up, down, left, right), so it reacts to changes in the "slope" of the values,
# which makes it useful for detecting edges.
kernel = np.array([[0, 1, 0],
                   [1, -4, 1],
                   [0, 1, 0]], dtype=np.float32)

# TensorFlow's conv2d expects 4-D tensors:
#   input  -> (batch, height, width, channels)              = (1, 5, 5, 1)
#   kernel -> (height, width, in_channels, out_channels)    = (3, 3, 1, 1)
# So I reshape the 2-D arrays to add those extra dimensions of size 1.
x = tf.constant(input_matrix.reshape(1, 5, 5, 1))
k = tf.constant(kernel.reshape(3, 3, 1, 1))

print("Input matrix:")
print(input_matrix.astype(int))
print("\nKernel:")
print(kernel.astype(int))


def numpy_conv_valid(image, kern, stride):
    # Manual convolution with no padding, to double check TensorFlow.
    # Slide the kernel over the image, jumping `stride` pixels each time. At every
    # position, multiply the overlapping numbers and add them all up.
    # (Deep learning libraries don't flip the kernel. Strictly speaking that's
    # cross-correlation, but this kernel is symmetric so it doesn't matter here.)
    kh, kw = kern.shape
    out_h = (image.shape[0] - kh) // stride + 1
    out_w = (image.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = image[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * kern)
    return out


# ---- Steps 3 and 4: run the four combinations and print each feature map ----
# VALID = no padding. The kernel only goes where it fits completely inside the
#         input, so the output shrinks: (5 - 3) / stride + 1.
# SAME  = TensorFlow pads the edges with zeros so that output size = input size
#         divided by the stride (rounded up). With stride 1 the output stays 5x5.
for stride in [1, 2]:
    for padding in ["VALID", "SAME"]:
        out = tf.nn.conv2d(x, k, strides=stride, padding=padding)
        feature_map = out.numpy().squeeze()  # drop the extra size-1 dimensions to get 2-D back

        print(f"\n--- Stride = {stride}, Padding = '{padding}' -> output shape {feature_map.shape} ---")
        print(feature_map.astype(int))

        # For the VALID cases, compare with my NumPy version
        if padding == "VALID":
            manual = numpy_conv_valid(input_matrix, kernel, stride)
            print("Matches the NumPy calculation:", np.allclose(feature_map, manual))

# Why the VALID outputs are all zeros:
# Inside the matrix every value goes up by exactly 1 to the right and 5 going
# down, so for any pixel (up + down + left + right) = 4 * centre and the Laplacian
# gives 0. The SAME outputs have non-zero values only around the border, because
# that's where the zero padding breaks the pattern.
print("\nNote: the VALID outputs are all 0 because the input increases at a constant")
print("rate, so the Laplacian (which measures change in slope) is 0 everywhere inside.")
print("The non-zero values in the SAME outputs come from the zero padding at the borders.")
