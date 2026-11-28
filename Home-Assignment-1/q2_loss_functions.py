# CS5720 Home Assignment 1 - Q2: Loss functions (MSE vs categorical cross-entropy)
# Shailesh Dhar Dwivedi (700767923)
#
# A loss function measures how far the model's predictions are from the right
# answers. Lower is better. Here I compute two common losses, Mean Squared Error
# and Categorical Cross-Entropy, on the same data. Then I change the predictions
# a little to see how each loss reacts, and plot the results as a bar chart.

import os

import matplotlib
# "Agg" lets matplotlib save the chart straight to a PNG file without opening a
# window, so the script doesn't stop and wait for me to close a plot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

# Folder where the chart gets saved (created if it isn't there yet).
os.makedirs("outputs", exist_ok=True)

# ---- Step 1: true values and predictions ----
# y_true holds the correct answers for 3 samples, each belonging to one of 3 classes.
# It's one-hot encoded: a 1 marks the correct class and everything else is 0.
# So sample 1 is class 0, sample 2 is class 1 and sample 3 is class 2.
y_true = tf.constant([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])

# These are what a model might predict. Each row is a set of probabilities that
# adds up to 1, like the output of a softmax layer.
# Besides the original predictions, I made two modified versions for step 3:
#   - "Slightly better": more probability on the correct class
#   - "Slightly worse":  less probability on the correct class
predictions = {
    "Original": tf.constant([[0.8, 0.1, 0.1],
                             [0.2, 0.7, 0.1],
                             [0.1, 0.2, 0.7]]),
    "Slightly better": tf.constant([[0.9, 0.05, 0.05],
                                    [0.1, 0.85, 0.05],
                                    [0.05, 0.1, 0.85]]),
    "Slightly worse": tf.constant([[0.6, 0.2, 0.2],
                                   [0.3, 0.5, 0.2],
                                   [0.2, 0.3, 0.5]]),
}

# ---- Step 2: set up the two loss functions ----
# MSE: squares the difference between every true value and predicted value,
#      then takes the average. Every class counts, not just the correct one.
# CCE: takes -log of the probability the model gave to the correct class and
#      averages it over the samples. It only cares how confident the model was
#      about the right answer.
mse_fn = tf.keras.losses.MeanSquaredError()
cce_fn = tf.keras.losses.CategoricalCrossentropy()

# ---- Step 3: compute both losses for each set of predictions ----
# The values go into lists so I can plot them afterwards.
mse_values, cce_values = [], []
print(f"{'Predictions':<17}{'MSE':>10}{'CCE':>10}")
print("-" * 37)
for name, y_pred in predictions.items():
    mse = mse_fn(y_true, y_pred).numpy()
    cce = cce_fn(y_true, y_pred).numpy()
    mse_values.append(mse)
    cce_values.append(cce)
    print(f"{name:<17}{mse:>10.4f}{cce:>10.4f}")

# What I noticed: both losses go down for the better predictions and up for the
# worse ones, but CCE changes a lot more. That's because of the log. When the
# probability of the correct class drops, -log(p) grows fast, while MSE on
# probabilities can never go above 1.
print("\nBoth losses drop when predictions get closer to the labels and go up")
print("when they get worse. CCE moves by much bigger amounts than MSE.")

# ---- Step 4: plot the losses with matplotlib ----
# A grouped bar chart puts the MSE bar and the CCE bar next to each other for
# each prediction set, so they're easy to compare.
labels = list(predictions.keys())
x = range(len(labels))
width = 0.35  # width of each bar; MSE gets shifted left, CCE right

fig, ax = plt.subplots(figsize=(8, 5))
mse_bars = ax.bar([i - width / 2 for i in x], mse_values, width, label="MSE")
cce_bars = ax.bar([i + width / 2 for i in x], cce_values, width, label="Categorical Cross-Entropy")

# Write the exact value on top of each bar so you don't have to guess from the axis.
ax.bar_label(mse_bars, fmt="%.3f")
ax.bar_label(cce_bars, fmt="%.3f")

# Axis labels, title and legend
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Loss")
ax.set_title("MSE vs. Categorical Cross-Entropy for different predictions")
ax.legend()
fig.tight_layout()  # stops labels from getting cut off at the edges

# Save the chart as a PNG in the outputs folder
chart_path = os.path.join("outputs", "q2_loss_comparison.png")
fig.savefig(chart_path, dpi=120)
print(f"\nSaved chart to {chart_path}")
