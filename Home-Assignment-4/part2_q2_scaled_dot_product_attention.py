# CS5720 Home Assignment 4 - Part II, Q2: Scaled dot-product attention
# Shailesh Dhar Dwivedi (700767923)
#
# Here I implement the attention formula from the Transformer paper in NumPy:
#
#     Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V
#
# Each row of Q is a query ("what this word is looking for"), each row of K is a
# key ("what this word offers to be matched on"), and each row of V is a value
# (the information that actually gets passed along).

import numpy as np

# Print with 4 decimals, and without scientific notation, so the matrices are easy to read
np.set_printoptions(precision=4, suppress=True)


def softmax(x):
    # Softmax along each row, so the weights in every row are positive and add up to 1.
    # Subtracting the row maximum first doesn't change the result (it cancels out),
    # but it stops np.exp from overflowing when the scores are large.
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    # d = size of each key vector (the number of columns in K)
    d = K.shape[-1]

    # Step 1: dot product of Q and K transposed. Entry [i, j] measures how well
    # query i matches key j, i.e. how relevant word j is to word i.
    scores = Q @ K.T
    print("Step 1 - Q K^T (raw scores):")
    print(scores)

    # Step 2: divide by sqrt(d). Without this, the dot products get bigger as d
    # grows, which pushes softmax towards 0/1 outputs with tiny gradients.
    scaled = scores / np.sqrt(d)
    print(f"\nStep 2 - divided by sqrt(d) = sqrt({d}) = {np.sqrt(d):.0f}:")
    print(scaled)

    # Step 3: softmax on each row turns the scores into attention weights.
    # Row i shows how much attention word i pays to each word.
    weights = softmax(scaled)

    # Step 4: weighted sum of the value vectors. Each output row is a mix of the
    # rows of V, blended according to that row's attention weights.
    output = weights @ V
    return weights, output


# Test inputs from the assignment
Q = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
K = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
V = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])

weights, output = scaled_dot_product_attention(Q, K, V)

print("\n1. Attention weights (after softmax):")
print(weights)
print("\n2. Final output (weights @ V):")
print(output)

# Quick sanity checks: every row of weights should add up to 1, and the first
# output row should equal 0.7311 * V[0] + 0.2689 * V[1]
print("\nEach row of weights sums to 1:", np.allclose(weights.sum(axis=1), 1.0))
print("Row 1 by hand:", weights[0, 0] * V[0] + weights[0, 1] * V[1])
