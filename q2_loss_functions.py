# CS5720 Home Assignment 1 - Q2: Loss functions (MSE vs categorical cross-entropy)
# Shailesh Dhar Dwivedi (700767923)

import os

import matplotlib
matplotlib.use("Agg")  # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt
import tensorflow as tf

os.makedirs("outputs", exist_ok=True)

# true labels, one-hot (3 samples, 3 classes)
y_true = tf.constant([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])

# predictions - each row adds up to 1 like a softmax output.
# I made a slightly better and a slightly worse version to see how the losses change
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

mse_fn = tf.keras.losses.MeanSquaredError()
cce_fn = tf.keras.losses.CategoricalCrossentropy()

mse_values, cce_values = [], []
print(f"{'Predictions':<17}{'MSE':>10}{'CCE':>10}")
print("-" * 37)
for name, y_pred in predictions.items():
    mse = mse_fn(y_true, y_pred).numpy()
    cce = cce_fn(y_true, y_pred).numpy()
    mse_values.append(mse)
    cce_values.append(cce)
    print(f"{name:<17}{mse:>10.4f}{cce:>10.4f}")

# CCE uses -log(p) of the correct class so it reacts a lot more when
# the model gets less confident. MSE on probabilities can't go above 1.
print("\nBoth losses drop when predictions get closer to the labels and go up")
print("when they get worse. CCE moves by much bigger amounts than MSE.")

# grouped bar chart, MSE and CCE side by side for each case
labels = list(predictions.keys())
x = range(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
mse_bars = ax.bar([i - width / 2 for i in x], mse_values, width, label="MSE")
cce_bars = ax.bar([i + width / 2 for i in x], cce_values, width, label="Categorical Cross-Entropy")
ax.bar_label(mse_bars, fmt="%.3f")
ax.bar_label(cce_bars, fmt="%.3f")

ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Loss")
ax.set_title("MSE vs. Categorical Cross-Entropy for different predictions")
ax.legend()
fig.tight_layout()

chart_path = os.path.join("outputs", "q2_loss_comparison.png")
fig.savefig(chart_path, dpi=120)
print(f"\nSaved chart to {chart_path}")
