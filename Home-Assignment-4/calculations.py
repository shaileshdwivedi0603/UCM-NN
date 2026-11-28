# CS5720 Home Assignment 4 - checking the hand calculations
# Shailesh Dhar Dwivedi (700767923)
#
# I did Part I Q2 and Part III by hand in the README. This script repeats the
# same steps in NumPy so I can double check the numbers.

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


# =============================================================================
# Part I, Question 2 (b) and (c): dot-product attention with one decoder state
# =============================================================================
print("=== Part I, Q2 ===")
s = np.array([1, 0])                  # decoder state
H = np.array([[1, 0],                 # h1
              [0, 1],                 # h2
              [1, 1]])                # h3  (one encoder hidden state per row)

# (b) score for each encoder state: e_i = s . h_i
scores = H @ s
print("(b) scores e1, e2, e3:", scores)

# (c) softmax turns the scores into weights, then the context vector is the
#     weighted sum of the encoder states
weights = softmax(scores)
context = weights @ H
print("(c) attention weights:", np.round(weights, 3))
print("    context vector:   ", np.round(context, 3))

# =============================================================================
# Part III: new representation of the third input token (unscaled self-attention)
# =============================================================================
# This uses the numerical example from class: three 4-dimensional inputs and
# fixed weight matrices that turn each input into a 3-dimensional key, query
# and value.
print("\n=== Part III ===")
X = np.array([[1, 0, 1, 0],   # input 1
              [0, 2, 0, 2],   # input 2
              [1, 1, 1, 1]])  # input 3

W_key = np.array([[0, 0, 1],
                  [1, 1, 0],
                  [0, 1, 0],
                  [1, 1, 0]])
W_query = np.array([[1, 0, 1],
                    [1, 0, 0],
                    [0, 0, 1],
                    [0, 1, 1]])
W_value = np.array([[0, 2, 0],
                    [0, 3, 0],
                    [1, 0, 3],
                    [1, 1, 0]])

# Step 1: keys, queries and values for every input (each row = one input)
keys = X @ W_key
queries = X @ W_query
values = X @ W_value
print("Keys:\n", keys)
print("Values:\n", values)

# Step 2: the query of input 3 is the one doing the "looking"
q3 = queries[2]
print("Query for input 3:", q3)

# Step 3: unscaled attention scores = q3 . each key (no division by sqrt(d), as in class)
scores3 = keys @ q3
print("Attention scores (q3 . k1, q3 . k2, q3 . k3):", scores3)

# Step 4: softmax, then round to ONE decimal place like in the lecture
weights3 = softmax(scores3)
weights3_rounded = np.round(weights3, 1)
print("Softmax (exact):        ", weights3)
print("Softmax (rounded to 0.1):", weights3_rounded)

# Step 5: multiply each value vector by its rounded weight
weighted_values = weights3_rounded[:, None] * values
print("Weighted values:\n", weighted_values)

# Step 6: add them up to get the new representation of input 3
output3 = weighted_values.sum(axis=0)
print("Output for input 3:", output3)
