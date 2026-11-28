# CS5720 Home Assignment 1 - Q1: Tensor manipulations & reshaping
# Shailesh Dhar Dwivedi (700767923)

import tensorflow as tf

tf.random.set_seed(42)  # so I get the same numbers every run


def describe(name, tensor):
    # tf.rank = number of dimensions, tf.shape = size along each dimension
    print(f"{name}: rank = {tf.rank(tensor).numpy()}, shape = {tf.shape(tensor).numpy()}")


# 1. random 4x6 tensor (values between 0 and 1)
original = tf.random.uniform(shape=(4, 6))
print("Original tensor (4, 6):")
print(original.numpy(), "\n")

# 2. rank and shape before reshaping
print("Before reshaping:")
describe("original", original)
print()

# 3. reshape to (2, 3, 4) - works because 4*6 = 2*3*4 = 24 elements
reshaped = tf.reshape(original, (2, 3, 4))
print("After reshape:")
describe("reshaped", reshaped)

# then transpose to (3, 2, 4) by swapping the first two axes
transposed = tf.transpose(reshaped, perm=[1, 0, 2])
print("After transpose:")
describe("transposed", transposed)
print()

# 4. broadcasting a (1, 4) tensor onto the (3, 2, 4) one
small = tf.constant([[1.0, 2.0, 3.0, 4.0]])
print("Broadcasting:")
describe("small", small)

# broadcast_to just to show what shape it gets stretched to
describe("small broadcast to", tf.broadcast_to(small, tf.shape(transposed)))

# normally you just add them and TF broadcasts on its own
result = transposed + small
describe("transposed + small", result)
print("\nFirst slice of the result (1, 2, 3, 4 added to each row):")
print(result[0].numpy(), "\n")

# 5. how broadcasting works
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
