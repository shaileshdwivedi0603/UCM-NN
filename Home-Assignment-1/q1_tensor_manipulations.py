# CS5720 Home Assignment 1 - Q1: Tensor manipulations & reshaping
# Shailesh Dhar Dwivedi (700767923)
#
# In this part I create a random tensor, check its rank and shape, change its
# shape with reshape and transpose, and then add a smaller tensor to it to see
# how broadcasting works in TensorFlow.

import tensorflow as tf

# Setting a seed means the "random" numbers come out the same every time I run
# the script, which makes it easier to compare outputs and record the demo.
tf.random.set_seed(42)


def describe(name, tensor):
    # Small helper so I don't repeat the same print line everywhere.
    # tf.rank tells how many dimensions (axes) the tensor has, e.g. a matrix is rank 2.
    # tf.shape tells how big each of those dimensions is, e.g. [4 6] = 4 rows, 6 columns.
    # Both return tensors, so .numpy() turns them into normal values for printing.
    print(f"{name}: rank = {tf.rank(tensor).numpy()}, shape = {tf.shape(tensor).numpy()}")


# ---- Step 1: create a random tensor of shape (4, 6) ----
# tf.random.uniform fills the tensor with random floats between 0 and 1.
# This gives a 4x6 matrix, so 24 numbers in total.
original = tf.random.uniform(shape=(4, 6))
print("Original tensor (4, 6):")
print(original.numpy(), "\n")

# ---- Step 2: find its rank and shape ----
# It should come out as rank 2 (rows and columns) with shape [4 6].
print("Before reshaping:")
describe("original", original)
print()

# ---- Step 3: reshape to (2, 3, 4), then transpose to (3, 2, 4) ----
# Reshape doesn't change the values or their order, it just groups the same 24
# numbers differently. Here it's 2 blocks, each with 3 rows of 4 numbers.
# This only works because 4*6 and 2*3*4 are both 24. If the totals didn't match,
# TensorFlow would throw an error.
reshaped = tf.reshape(original, (2, 3, 4))
print("After reshape:")
describe("reshaped", reshaped)

# Transpose actually rearranges the data by reordering the axes.
# perm=[1, 0, 2] means: the new first axis is the old second axis (size 3),
# the new second axis is the old first axis (size 2), and the last axis
# (size 4) stays where it is. So (2, 3, 4) becomes (3, 2, 4).
transposed = tf.transpose(reshaped, perm=[1, 0, 2])
print("After transpose:")
describe("transposed", transposed)
print()

# ---- Step 4: broadcast a smaller (1, 4) tensor and add it ----
# This is a single row of 4 numbers. Its shapes don't match the (3, 2, 4) tensor,
# but the last dimension is 4 in both, so TensorFlow can broadcast it.
small = tf.constant([[1.0, 2.0, 3.0, 4.0]])
print("Broadcasting:")
describe("small", small)

# tf.broadcast_to stretches the small tensor to the full (3, 2, 4) shape.
# I only use it here to show what shape TensorFlow turns it into behind the scenes.
describe("small broadcast to", tf.broadcast_to(small, tf.shape(transposed)))

# In real code you just use + and TensorFlow does the broadcasting automatically.
# Every row of the big tensor gets 1, 2, 3 and 4 added to its four columns.
result = transposed + small
describe("transposed + small", result)

# Printing the first slice so you can see the numbers really went up by 1, 2, 3, 4
# compared with the original values.
print("\nFirst slice of the result (1, 2, 3, 4 added to each row):")
print(result[0].numpy(), "\n")

# ---- Step 5: explain how broadcasting works ----
# The same explanation is in the README, I'm just printing it here as well.
print("""How broadcasting works:
  TF compares the shapes starting from the last dimension. Two dims are
  compatible if they're equal or one of them is 1. If one tensor has fewer
  dims, it gets 1s added at the front.

      transposed : (3, 2, 4)
      small      :    (1, 4)  -> (1, 1, 4)
      result     : (3, 2, 4)

  The size-1 dims get repeated to match, so [1, 2, 3, 4] is added to every
  row. Nothing is actually copied in memory. If the dims don't match and
  neither is 1 (like 4 and 3) you get an error.""")
