# CS5720 Home Assignment 3 - Part II, Q1: 2-D convolution from scratch
# Shailesh Dhar Dwivedi (700767923)
#
# Here I implement convolution myself with plain NumPy loops, without using any
# built-in convolution function. The filter slides over the input, and at each
# position I multiply the overlapping values and add them up (a dot product).

import numpy as np

# ---- a. Store the input and the filter as NumPy arrays ----
input_matrix = np.array([[1, 1, 1, 0, 0],
                         [0, 1, 1, 1, 0],
                         [0, 0, 1, 1, 1],
                         [0, 0, 1, 1, 0],
                         [0, 1, 1, 0, 0]])

# This filter has 1s in the corners and the centre (an "X" shape), so each output
# value counts how many of those five positions are 1 in the input patch.
filter_kernel = np.array([[1, 0, 1],
                          [0, 1, 0],
                          [1, 0, 1]])


def convolve2d(image, kernel, stride=1, padding=0):
    # Add zero padding around the border if needed. The assignment uses padding = 0,
    # so this doesn't change anything here, but it makes the function complete.
    if padding > 0:
        image = np.pad(image, padding, mode="constant", constant_values=0)

    n_h, n_w = image.shape
    f_h, f_w = kernel.shape

    # Output size from the formula  N_out = (N - F + 2P) / S + 1
    # (the padding is already included in the image size at this point)
    out_h = (n_h - f_h) // stride + 1
    out_w = (n_w - f_w) // stride + 1
    output = np.zeros((out_h, out_w), dtype=image.dtype)

    # ---- b. Slide the filter over the input ----
    # i and j are positions in the output. Multiplying by the stride gives the
    # top-left corner of the matching patch in the input.
    for i in range(out_h):
        for j in range(out_w):
            row = i * stride
            col = j * stride
            patch = image[row:row + f_h, col:col + f_w]  # the 3x3 region under the filter

            # ---- c. Dot product at this location ----
            # Multiply the patch and the filter element by element, then sum everything up
            output[i, j] = np.sum(patch * kernel)
    return output


print("Input (5x5):")
print(input_matrix)
print("\nFilter (3x3):")
print(filter_kernel)

# ---- d. and e. Print the output feature map and its shape (stride 1, padding 0) ----
feature_map = convolve2d(input_matrix, filter_kernel, stride=1, padding=0)
print("\nOutput feature map (stride = 1, padding = 0):")
print(feature_map)
print("Output shape:", feature_map.shape)

# To show how one value is calculated, here's the top-left output step by step
top_left = input_matrix[0:3, 0:3]
print("\nExample - top-left patch:")
print(top_left)
print("patch * filter =")
print(top_left * filter_kernel)
print("sum =", np.sum(top_left * filter_kernel))

# ---- f. What changes with stride 2 ----
# With stride 2 the filter jumps two positions at a time, so it only visits rows and
# columns 0 and 2. The output size becomes (5 - 3) / 2 + 1 = 2, so 2x2 instead of 3x3.
feature_map_s2 = convolve2d(input_matrix, filter_kernel, stride=2, padding=0)
print("\nFor comparison, stride = 2:")
print(feature_map_s2)
print("Output shape:", feature_map_s2.shape)

print("""
Effect of changing the stride from 1 to 2:
  The filter moves 2 positions per step instead of 1, so it visits fewer
  locations. The output shrinks from 3x3 to 2x2, since (5 - 3) / 2 + 1 = 2. The
  stride-2 output is the same as taking every other row and column of the stride-1
  output, so some detail is lost, but there's less computation and a smaller
  feature map. That's why stride 2 is often used to downsample in CNNs.""")
