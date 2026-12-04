#!/usr/bin/env python
# coding: utf-8

# # Neural Networks and Deep Learning Project: CNNs and RNNs
# 
# **CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**
# 
# - **Name:** Shailesh Dhar Dwivedi
# - **Student ID:** 700767923
# - **Email:** sxd79230@ucmo.edu
# 
# This notebook has both parts of the project:
# 
# - **Task A, CNN image classification:** Fashion-MNIST (10 clothing classes). I train a baseline CNN, evaluate it, then run a controlled experiment where dropout is the only change.
# - **Task B, RNN sequence classification:** IMDB movie reviews (positive or negative). I train SimpleRNN, LSTM and GRU models with identical settings and compare them.
# 
# The last section summarises the best result from each part. The full written report is in `REPORT.md`.
# 
# **Contents**
# 0. Setup
# 1. Task A: CNN (steps 1-9 + analysis)
# 2. Task B: RNN (steps 10-18 + analysis)
# 3. Summary of main findings

# ## 0. Setup

# In[1]:


import os, time, json

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)

# Fixes the seeds for Python, NumPy and TensorFlow so the results can be repeated
# (as closely as CPU training allows).
tf.keras.utils.set_random_seed(42)

# Every figure gets saved here too, so the report can use them
os.makedirs("outputs", exist_ok=True)

# All the important numbers go into this dictionary and get saved to
# outputs/results.json at the end, so the report uses exactly these values.
results = {"cnn": {}, "rnn": {}}

print("TensorFlow", tf.__version__)


# In[2]:


def plot_history(histories, title, filename):
    # Draws training (solid) and validation (dashed) accuracy and loss for one or
    # more models, side by side. histories is a dict of {model name: history.history}.
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, (name, h) in enumerate(histories.items()):
        color = f"C{i}"
        epochs = range(1, len(h["accuracy"]) + 1)
        ax_acc.plot(epochs, h["accuracy"], color=color, label=f"{name} - train")
        ax_acc.plot(epochs, h["val_accuracy"], color=color, linestyle="--", label=f"{name} - validation")
        ax_loss.plot(epochs, h["loss"], color=color, label=f"{name} - train")
        ax_loss.plot(epochs, h["val_loss"], color=color, linestyle="--", label=f"{name} - validation")
    ax_acc.set_title("Accuracy"); ax_acc.set_ylabel("Accuracy")
    ax_loss.set_title("Loss"); ax_loss.set_ylabel("Loss")
    for ax in (ax_acc, ax_loss):
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join("outputs", filename), dpi=120)
    plt.show()


def summarize_history(h):
    # A few numbers that describe how training went
    best_epoch = int(np.argmin(h["val_loss"])) + 1
    return {
        "final_train_acc": float(h["accuracy"][-1]),
        "final_val_acc": float(h["val_accuracy"][-1]),
        "final_train_loss": float(h["loss"][-1]),
        "final_val_loss": float(h["val_loss"][-1]),
        "best_val_loss_epoch": best_epoch,
        "train_val_gap": float(h["accuracy"][-1] - h["val_accuracy"][-1]),  # big positive gap = overfitting
        "history": {k: [float(v) for v in vals] for k, vals in h.items()},
    }


# ---
# # Task A: CNN Image Classification (Fashion-MNIST)
# 
# Fashion-MNIST is one of the recommended datasets. It has 70,000 grayscale 28 × 28 images of clothing in 10 classes. It's harder than the digit MNIST because several classes look alike (shirt, T-shirt, pullover and coat), which makes the confusion analysis more interesting. It also trains fast enough on a CPU to run a proper experiment.
# 
# ### Step 1: Load the dataset

# In[3]:


(x_train_img, y_train_img), (x_test_img, y_test_img) = tf.keras.datasets.fashion_mnist.load_data()

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

print(f"Training samples : {x_train_img.shape[0]:,}")
print(f"Test samples     : {x_test_img.shape[0]:,}")
print(f"Image dimensions : {x_train_img.shape[1]} x {x_train_img.shape[2]} pixels, 1 channel (grayscale)")
print(f"Pixel value range: {x_train_img.min()} to {x_train_img.max()}")
print(f"Number of classes: {len(class_names)}")

results["cnn"]["dataset"] = {"train": int(x_train_img.shape[0]), "test": int(x_test_img.shape[0]),
                             "image_shape": [28, 28, 1], "classes": class_names}


# ### Step 2: Class distribution and example images

# In[4]:


# Count how many images there are of each class, in train and test
train_counts = np.bincount(y_train_img, minlength=10)
test_counts = np.bincount(y_test_img, minlength=10)
for name, tr, te in zip(class_names, train_counts, test_counts):
    print(f"{name:<12} train = {tr:,}   test = {te:,}")

fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(10)
ax.bar(x - 0.2, train_counts, 0.4, label="train")
ax.bar(x + 0.2, test_counts, 0.4, label="test")
ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha="right")
ax.set_ylabel("Number of images"); ax.set_title("Fashion-MNIST class distribution"); ax.legend()
fig.tight_layout(); fig.savefig("outputs/cnn_class_distribution.png", dpi=120); plt.show()

results["cnn"]["dataset"]["train_counts"] = train_counts.tolist()
results["cnn"]["dataset"]["test_counts"] = test_counts.tolist()


# The dataset is **perfectly balanced**: 6,000 training and 1,000 test images per class. So accuracy is a fair overall metric here, and no class weighting or resampling is needed.

# In[5]:


# Show 3 random examples from each class, one class per column
fig, axes = plt.subplots(3, 10, figsize=(14, 4.6))
rng = np.random.default_rng(0)
for c in range(10):
    idx = rng.choice(np.where(y_train_img == c)[0], 3, replace=False)
    for r in range(3):
        axes[r, c].imshow(x_train_img[idx[r]], cmap="gray")
        axes[r, c].axis("off")
    axes[0, c].set_title(class_names[c], fontsize=9)
fig.suptitle("Example images from each class")
fig.tight_layout(); fig.savefig("outputs/cnn_sample_images.png", dpi=120); plt.show()


# ### Step 3: Preparing the data
# 
# - **Scaling:** pixel values are divided by 255, so they go from 0-255 to 0-1. Small, consistent input values help gradient descent train smoothly.
# - **Shape:** Conv2D layers expect a channel dimension, so each image goes from (28, 28) to **(28, 28, 1)**.
# - **Labels:** the labels stay as integers 0-9 and I use **sparse categorical cross-entropy**, which does the same job as one-hot labels with categorical cross-entropy but uses less memory.
# - **Validation set:** 10% of the training images (6,000) are held out by Keras (`validation_split=0.1`) to draw the validation curves. The test set isn't touched until the final evaluation.

# In[6]:


x_train_cnn = (x_train_img / 255.0).astype("float32")[..., np.newaxis]
x_test_cnn = (x_test_img / 255.0).astype("float32")[..., np.newaxis]
print("Train input:", x_train_cnn.shape, "Test input:", x_test_cnn.shape)
print("Value range after scaling:", x_train_cnn.min(), "to", x_train_cnn.max())


# ### Step 4: CNN architecture
# 
# The baseline is a standard small CNN with two convolution blocks:
# 
# | Layer | Details | Purpose |
# |---|---|---|
# | Conv2D | 32 filters, 3×3, ReLU, same padding | learns low-level patterns (edges, corners, textures) |
# | MaxPooling2D | 2×2 | halves the size (28→14), keeps the strongest responses |
# | Conv2D | 64 filters, 3×3, ReLU, same padding | combines low-level patterns into shapes and parts (collars, sleeves, heels) |
# | MaxPooling2D | 2×2 | 14→7 |
# | Flatten | | 7×7×64 feature maps → a vector of 3,136 values |
# | Dense | 128, ReLU | combines the features to make a decision |
# | Dense | 10, softmax | one probability per class |
# 
# The **modified** model for the experiment is exactly the same, with **Dropout** added: 0.25 after each pooling layer and 0.5 after the Dense(128) layer. Everything else is unchanged, including the layers, filters, optimizer, learning rate, batch size, epochs and seed, so any difference comes from dropout.

# In[7]:


def build_cnn(dropout=False):
    # dropout=False gives the baseline; dropout=True gives the modified model.
    # The flag only adds the Dropout layers, nothing else changes.
    model = tf.keras.Sequential(name="CNN_dropout" if dropout else "CNN_baseline")
    model.add(layers.Input(shape=(28, 28, 1)))

    # Convolution block 1
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    if dropout:
        model.add(layers.Dropout(0.25))

    # Convolution block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    if dropout:
        model.add(layers.Dropout(0.25))

    # Classifier
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    if dropout:
        model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation="softmax"))
    return model


build_cnn(dropout=False).summary()


# ### Step 5: Training the baseline CNN
# 
# | Setting | Value |
# |---|---|
# | Optimizer | Adam |
# | Learning rate | 0.001 |
# | Batch size | 128 |
# | Epochs | 15 |
# | Loss function | sparse categorical cross-entropy |
# | Validation | 10% of training data |

# In[8]:


CNN_SETTINGS = {"optimizer": "Adam", "learning_rate": 1e-3, "batch_size": 128, "epochs": 15,
                "loss": "sparse_categorical_crossentropy", "validation_split": 0.1}
results["cnn"]["settings"] = CNN_SETTINGS


def train_cnn(dropout):
    # Same seed before each run so both models start from the same random state
    tf.keras.utils.set_random_seed(42)
    model = build_cnn(dropout)
    model.compile(optimizer=tf.keras.optimizers.Adam(CNN_SETTINGS["learning_rate"]),
                  loss=CNN_SETTINGS["loss"], metrics=["accuracy"])
    start = time.perf_counter()
    history = model.fit(x_train_cnn, y_train_img,
                        epochs=CNN_SETTINGS["epochs"],
                        batch_size=CNN_SETTINGS["batch_size"],
                        validation_split=CNN_SETTINGS["validation_split"],
                        verbose=2)
    train_time = time.perf_counter() - start
    return model, history.history, train_time


cnn_base, hist_base, time_base = train_cnn(dropout=False)
print(f"\nBaseline training time: {time_base:.1f} s")


# ### Step 6: Evaluating the baseline on the test set

# In[9]:


def evaluate_cnn(model, name):
    # Overall test accuracy, then precision, recall and F1 for each class
    test_loss, test_acc = model.evaluate(x_test_cnn, y_test_img, verbose=0)
    y_pred = model.predict(x_test_cnn, verbose=0).argmax(axis=1)
    print(f"{name}: test accuracy = {test_acc:.4f}, test loss = {test_loss:.4f}\n")
    print(classification_report(y_test_img, y_pred, target_names=class_names, digits=4))
    report = classification_report(y_test_img, y_pred, target_names=class_names, output_dict=True)
    return test_acc, test_loss, y_pred, report


base_acc, base_loss, base_pred, base_report = evaluate_cnn(cnn_base, "Baseline CNN")


# In[10]:


def plot_confusion(y_true, y_pred, labels, title, filename, rotate=True):
    # Rows = true class, columns = predicted class. The diagonal is correct predictions.
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7.5) if len(labels) > 2 else (5, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False,
        xticks_rotation=45 if rotate else "horizontal")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(os.path.join("outputs", filename), dpi=120); plt.show()
    return cm


def top_confusions(cm, labels, n=5):
    # The largest off-diagonal cells: the pairs of classes the model mixes up most
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = []
    for flat in np.argsort(off, axis=None)[::-1][:n]:
        t, p = np.unravel_index(flat, off.shape)
        pairs.append({"true": labels[t], "predicted": labels[p], "count": int(off[t, p])})
    return pairs


cm_base = plot_confusion(y_test_img, base_pred, class_names,
                         "Baseline CNN - confusion matrix (test set)", "cnn_confusion_baseline.png")
for p in top_confusions(cm_base, class_names):
    print(f"true {p['true']:<12} predicted as {p['predicted']:<12} {p['count']} times")


# ### Step 7: Baseline learning curves

# In[11]:


plot_history({"Baseline CNN": hist_base}, "Baseline CNN - training vs validation", "cnn_curves_baseline.png")
s = summarize_history(hist_base)
print(f"Final train acc {s['final_train_acc']:.4f} | val acc {s['final_val_acc']:.4f} | gap {s['train_val_gap']:.4f}")
print(f"Validation loss was lowest at epoch {s['best_val_loss_epoch']} of {CNN_SETTINGS['epochs']}")


# **Reading the curves:** training accuracy keeps going up (97.4% by epoch 15) and training loss keeps going down all the way to the last epoch. But the **validation loss reaches its lowest point at epoch 9 (0.228) and then rises to 0.29-0.31**, while validation accuracy levels off at about 91%. By the end, training accuracy is **6.1 percentage points higher** than validation accuracy. This is the classic sign of **overfitting**: after about epoch 9, the baseline starts memorising the training images instead of learning patterns that generalise. The model is clearly not underfitting, because training accuracy is high. This is the problem that the experiment in Step 8 tries to fix.

# ### Step 8: Controlled experiment (adding dropout)
# 
# **Hypothesis:** dropout randomly switches off neurons during training, so the network can't rely on any single feature and has to learn redundant, more general patterns. This should shrink the gap between training and validation accuracy and stop the validation loss from rising, improving test accuracy.
# 
# **What changes:** only the Dropout layers (0.25 / 0.25 / 0.5). Everything else is identical.

# In[12]:


cnn_drop, hist_drop, time_drop = train_cnn(dropout=True)
print(f"\nDropout model training time: {time_drop:.1f} s")


# In[13]:


drop_acc, drop_loss, drop_pred, drop_report = evaluate_cnn(cnn_drop, "CNN + Dropout")
cm_drop = plot_confusion(y_test_img, drop_pred, class_names,
                         "CNN + Dropout - confusion matrix (test set)", "cnn_confusion_dropout.png")
for p in top_confusions(cm_drop, class_names):
    print(f"true {p['true']:<12} predicted as {p['predicted']:<12} {p['count']} times")


# In[14]:


plot_history({"CNN + Dropout": hist_drop}, "CNN + Dropout - training vs validation", "cnn_curves_dropout.png")
# Both models on the same axes, to compare them directly
plot_history({"Baseline": hist_base, "Dropout": hist_drop},
             "Baseline vs Dropout - training and validation", "cnn_curves_comparison.png")


# ### Step 9: Comparing the original and modified CNN

# In[15]:


cnn_rows = []
for name, model, h, t, acc, loss, rep, cm in [
        ("Baseline CNN", cnn_base, hist_base, time_base, base_acc, base_loss, base_report, cm_base),
        ("CNN + Dropout", cnn_drop, hist_drop, time_drop, drop_acc, drop_loss, drop_report, cm_drop)]:
    s = summarize_history(h)
    row = {"model": name, "params": int(model.count_params()), "train_time_s": round(t, 1),
           "test_acc": float(acc), "test_loss": float(loss), "macro_f1": float(rep["macro avg"]["f1-score"]),
           "per_class_f1": {c: float(rep[c]["f1-score"]) for c in class_names},
           "top_confusions": top_confusions(cm, class_names), **s}
    cnn_rows.append(row)
    results["cnn"][name] = row

print(f"{'Model':<15}{'Params':>9}{'Time(s)':>9}{'Train acc':>11}{'Val acc':>9}{'Gap':>8}"
      f"{'Best ep':>9}{'Test acc':>10}{'Test loss':>11}{'Macro F1':>10}")
for r in cnn_rows:
    print(f"{r['model']:<15}{r['params']:>9,}{r['train_time_s']:>9}{r['final_train_acc']:>11.4f}"
          f"{r['final_val_acc']:>9.4f}{r['train_val_gap']:>8.4f}{r['best_val_loss_epoch']:>9}"
          f"{r['test_acc']:>10.4f}{r['test_loss']:>11.4f}{r['macro_f1']:>10.4f}")

print("\nPer-class F1 (baseline -> dropout):")
for c in class_names:
    print(f"  {c:<12} {cnn_rows[0]['per_class_f1'][c]:.4f} -> {cnn_rows[1]['per_class_f1'][c]:.4f}")


# ### Feature maps: what the first convolution layer sees
# 
# To show what the filters learn, this passes one test image through the trained dropout model and shows the output of the first Conv2D layer (32 feature maps). Each map shows where in the image that filter's pattern appears.

# In[16]:


# A small model that outputs the first conv layer's activations
first_conv = tf.keras.Model(inputs=cnn_drop.inputs, outputs=cnn_drop.layers[0].output)
sample = x_test_cnn[0:1]
maps = first_conv.predict(sample, verbose=0)[0]  # shape (28, 28, 32)

fig, axes = plt.subplots(4, 9, figsize=(13, 6))
axes[0, 0].imshow(sample[0, :, :, 0], cmap="gray"); axes[0, 0].set_title(f"input:\n{class_names[y_test_img[0]]}", fontsize=8)
for i, ax in enumerate(axes.flat):
    ax.axis("off")
    if 0 < i <= 32:
        ax.imshow(maps[:, :, i - 1], cmap="viridis"); ax.set_title(f"filter {i}", fontsize=7)
fig.suptitle("First Conv2D layer - feature maps for one test image")
fig.tight_layout(); fig.savefig("outputs/cnn_feature_maps.png", dpi=120); plt.show()


# ### CNN analysis questions
# 
# The answers below are based on the results above. The written report (`REPORT.md`) discusses them further.
# 
# **What kinds of visual patterns can convolutional filters learn?** Each filter is a small grid of weights that responds strongly wherever its pattern appears in the image. In the first layer the patterns are simple. The feature maps above show filters that light up on **vertical edges, horizontal edges, outlines, bright regions or dark regions** of the garment. Deeper layers combine those responses into more complex, class-specific shapes: **collars, sleeves, straps, the sole and heel of a shoe, the handle of a bag**. The same filter is applied across the whole image (weight sharing), so a pattern is detected wherever it appears.
# 
# **What is the purpose of pooling in this model?** Each 2×2 max-pooling layer keeps only the strongest response in each 2×2 window and halves the width and height (28→14→7). This (1) cuts computation and the number of weights in the Dense layer by 16× compared with no pooling, (2) makes the model tolerant to small shifts of the garment in the image, and (3) lets the next convolution layer see a larger area of the original image (a bigger receptive field).
# 
# **Which classes were confused most often?** The mistakes are concentrated in the **upper-body garments**. For the baseline, the top confusions were **Shirt → T-shirt/top (150 test images), Shirt → Coat (118), Shirt → Pullover (81), Pullover → Coat (62) and T-shirt/top → Shirt (56)**. **Shirt is by far the hardest class**, with an F1 of only 0.715 for the baseline and 0.749 with dropout, compared with 0.98-0.99 for Trouser and Bag. At 28×28 grayscale, these garments have almost the same silhouette (a torso shape, with or without sleeves), and the details that separate them, like buttons, collars or fabric texture, are only a few pixels or are lost completely. Classes with a distinctive shape (Trouser, Bag, Sandal, Sneaker, Ankle boot) are almost never confused.
# 
# **Did the modified CNN improve generalization, reduce overfitting, or change training efficiency?** Yes, on the first two:
# - **Generalisation improved:** test accuracy went from **90.81% to 91.91%**, test loss from 0.331 to 0.223, and macro F1 from 0.906 to 0.918. F1 went up for 8 of the 10 classes, including the hard ones (Shirt +0.034, Pullover +0.017).
# - **Overfitting was largely removed:** the train/validation gap went from **+6.1 points to −0.6 points**, and validation loss kept falling for all 15 epochs (best at epoch 15, 0.208) instead of rising after epoch 9.
# - **Training efficiency:** dropout adds **no parameters** (both have 421,642). The dropout model learns more slowly on the training set (91.7% vs 97.4% training accuracy after 15 epochs), because half its dense neurons are switched off at random. Its measured training time was actually shorter (295 s vs 433 s), but that's laptop timing noise and not an effect of dropout, which adds a tiny amount of work per step. The fair conclusion is that both cost about the same per epoch. Because the dropout model is still improving at epoch 15, it could probably benefit from more epochs, while the baseline should have been stopped at about epoch 9.

# ---
# # Task B: RNN Sequence Classification (IMDB)
# 
# ### Step 10: Load the dataset
# 
# The **IMDB** dataset has 50,000 movie reviews labeled by sentiment. The **prediction target** is binary: **1 = positive, 0 = negative** (2 classes). Keras splits it into 25,000 training and 25,000 test reviews. I keep the 10,000 most frequent words.

# In[17]:


VOCAB_SIZE = 10_000
(x_train_seq, y_train_seq), (x_test_seq, y_test_seq) = tf.keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)

print("Prediction target: review sentiment (0 = negative, 1 = positive)")
print("Number of classes: 2")
print(f"Training reviews : {len(x_train_seq):,}")
print(f"Test reviews     : {len(x_test_seq):,}")
print(f"Vocabulary kept  : {VOCAB_SIZE:,} most frequent words")
results["rnn"]["dataset"] = {"train": len(x_train_seq), "test": len(x_test_seq), "classes": ["negative", "positive"],
                             "vocab_size": VOCAB_SIZE}


# ### Step 11: Sequence lengths, label distribution and how words become numbers

# In[18]:


# Label distribution
for split, y in [("train", y_train_seq), ("test", y_test_seq)]:
    neg, pos = np.bincount(y)
    print(f"{split}: negative = {neg:,}  positive = {pos:,}")

# Sequence lengths (number of words per review)
lengths = np.array([len(s) for s in x_train_seq])
MAX_LEN = 200
print(f"\nReview length (words): mean = {lengths.mean():.0f}, median = {np.median(lengths):.0f}, "
      f"min = {lengths.min()}, max = {lengths.max()}")
print(f"25th / 75th / 90th percentile: {np.percentile(lengths, 25):.0f} / "
      f"{np.percentile(lengths, 75):.0f} / {np.percentile(lengths, 90):.0f}")
print(f"Reviews with <= {MAX_LEN} words: {np.mean(lengths <= MAX_LEN) * 100:.1f}%")

results["rnn"]["dataset"].update({
    "label_counts_train": np.bincount(y_train_seq).tolist(), "label_counts_test": np.bincount(y_test_seq).tolist(),
    "length_mean": float(lengths.mean()), "length_median": float(np.median(lengths)),
    "length_min": int(lengths.min()), "length_max": int(lengths.max()),
    "length_p90": float(np.percentile(lengths, 90)), "pct_le_maxlen": float(np.mean(lengths <= MAX_LEN) * 100),
    "max_len": MAX_LEN})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.hist(lengths, bins=80, color="C0")
ax1.axvline(MAX_LEN, color="C3", linestyle="--", label=f"cut-off = {MAX_LEN}")
ax1.set_xlim(0, 1000); ax1.set_xlabel("Words per review"); ax1.set_ylabel("Number of reviews")
ax1.set_title("Review length distribution (training set)"); ax1.legend()
ax2.bar(["negative", "positive"], np.bincount(y_train_seq), color=["C3", "C2"])
ax2.set_title("Label distribution (training set)"); ax2.set_ylabel("Number of reviews")
fig.tight_layout(); fig.savefig("outputs/rnn_data_distribution.png", dpi=120); plt.show()


# The labels are **perfectly balanced** (12,500 per class in both splits), so accuracy is a fair metric. Review lengths are **very skewed**: most are short, but a long tail goes past 1,000 words.
# 
# **How words become numbers:** Keras provides IMDB already tokenized. Every word was given an integer id by frequency, where 1 is the most common word, and each review is stored as a list of these ids. Ids 0, 1 and 2 are reserved for padding, start-of-review and unknown/rare words, so real words are shifted by 3. With `num_words=10000`, any rarer word becomes the "unknown" id 2. Inside the model, an **Embedding layer** maps each id to a learned dense vector (64 numbers here). Words that are used in a similar way, like "great" and "excellent", end up with similar vectors during training.

# In[19]:


# Decode a review back into words to show the integer -> word mapping
word_index = tf.keras.datasets.imdb.get_word_index()
index_word = {i + 3: w for w, i in word_index.items()}
index_word.update({0: "<pad>", 1: "<start>", 2: "<unk>"})
example = x_train_seq[0]
print("As integers:", example[:20], "...")
print("As words:   ", " ".join(index_word.get(i, "?") for i in example[:20]), "...")
print("Label:", "positive" if y_train_seq[0] == 1 else "negative")


# ### Step 12: Preparing the sequences
# 
# An RNN processes a batch as one tensor, so every sequence has to be the same length. I use `pad_sequences` with **max length 200**:
# - shorter reviews are **padded with zeros at the start** ("pre" padding), so the real words are closest to the end, where the RNN's final hidden state is read from;
# - longer reviews are **truncated from the start**, keeping the last 200 words, where reviewers usually sum up their opinion.
# 
# 200 covers 57% of reviews completely, while keeping training time reasonable on a CPU, and it's long enough to show the long-sequence problems of a basic RNN.

# In[20]:


x_train_pad = tf.keras.utils.pad_sequences(x_train_seq, maxlen=MAX_LEN, padding="pre", truncating="pre")
x_test_pad = tf.keras.utils.pad_sequences(x_test_seq, maxlen=MAX_LEN, padding="pre", truncating="pre")
print("Train:", x_train_pad.shape, " Test:", x_test_pad.shape)
print("First review after padding (last 15 ids):", x_train_pad[0][-15:])


# ### Step 13: Recurrent model architecture
# 
# All three variants share the same structure. Only the recurrent layer changes:
# 
# | Layer | Details | Purpose |
# |---|---|---|
# | Embedding | 10,000 words → 64-d vectors | turns word ids into learned word vectors |
# | Recurrent layer | **SimpleRNN / LSTM / GRU**, 64 units | reads the review word by word and updates its hidden state; only the final state is passed on |
# | Dense | 1 unit, sigmoid | probability that the review is positive |
# 
# The **initial model** is the SimpleRNN, the most basic recurrent layer. The **controlled experiment** (Step 17) swaps it for an LSTM and then a GRU.

# In[21]:


RECURRENT_LAYERS = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}


def build_rnn(cell_name, units=64):
    model = tf.keras.Sequential(name=cell_name)
    model.add(layers.Input(shape=(MAX_LEN,)))
    model.add(layers.Embedding(VOCAB_SIZE, 64))
    model.add(RECURRENT_LAYERS[cell_name](units))  # the only part that changes between experiments
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


for name in RECURRENT_LAYERS:
    m = build_rnn(name)
    print(f"{name:<10} parameters: {m.count_params():,}")
build_rnn("SimpleRNN").summary()


# ### Step 14: Training settings
# 
# | Setting | Value |
# |---|---|
# | Optimizer | Adam |
# | Learning rate | 0.001 |
# | Batch size | 128 |
# | Epochs | 5 |
# | Recurrent units | 64 |
# | Embedding size | 64 |
# | Loss function | binary cross-entropy |
# | Validation | 20% of training data |

# In[22]:


RNN_SETTINGS = {"optimizer": "Adam", "learning_rate": 1e-3, "batch_size": 128, "epochs": 5,
                "recurrent_units": 64, "embedding_dim": 64, "loss": "binary_crossentropy",
                "validation_split": 0.2, "max_len": MAX_LEN}
results["rnn"]["settings"] = RNN_SETTINGS


def train_and_evaluate_rnn(cell_name):
    tf.keras.utils.set_random_seed(42)  # same starting point for every variant
    model = build_rnn(cell_name, RNN_SETTINGS["recurrent_units"])
    model.compile(optimizer=tf.keras.optimizers.Adam(RNN_SETTINGS["learning_rate"]),
                  loss=RNN_SETTINGS["loss"], metrics=["accuracy"])
    print(f"\n===== {cell_name} =====")
    start = time.perf_counter()
    history = model.fit(x_train_pad, y_train_seq, epochs=RNN_SETTINGS["epochs"],
                        batch_size=RNN_SETTINGS["batch_size"],
                        validation_split=RNN_SETTINGS["validation_split"], verbose=2)
    train_time = time.perf_counter() - start

    # Step 15: evaluation on the unseen test set
    y_prob = model.predict(x_test_pad, batch_size=512, verbose=0).ravel()
    y_pred = (y_prob > 0.5).astype(int)
    test_loss, test_acc = model.evaluate(x_test_pad, y_test_seq, batch_size=512, verbose=0)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test_seq, y_pred, average="binary")
    print(f"{cell_name}: test accuracy = {test_acc:.4f}, precision = {prec:.4f}, "
          f"recall = {rec:.4f}, F1 = {f1:.4f}, training time = {train_time:.0f} s")
    print(classification_report(y_test_seq, y_pred, target_names=["negative", "positive"], digits=4))

    row = {"model": cell_name, "params": int(model.count_params()), "train_time_s": round(train_time, 1),
           "test_acc": float(test_acc), "test_loss": float(test_loss),
           "precision": float(prec), "recall": float(rec), "f1": float(f1),
           "confusion_matrix": confusion_matrix(y_test_seq, y_pred).tolist(),
           **summarize_history(history.history)}
    results["rnn"][cell_name] = row
    return model, history.history, y_pred, row


# ### Steps 14-16: Train, evaluate and plot the initial model (SimpleRNN)

# In[23]:


rnn_simple, hist_simple, pred_simple, row_simple = train_and_evaluate_rnn("SimpleRNN")
plot_history({"SimpleRNN": hist_simple}, "SimpleRNN - training vs validation", "rnn_curves_simplernn.png")


# **SimpleRNN learning behaviour:** the curves show the typical problems of a basic RNN on long sequences. **Training accuracy climbs steadily to 96.3%**, but **validation accuracy jumps around**: 74.2% → 79.0% → 81.4% → **65.8%** → 77.4%. Validation loss is lowest at epoch 3 (0.441) and then shoots up to 0.74. So the model is both **unstable** and **overfitting**. It memorises the training reviews, but what it learns doesn't transfer reliably. The gradient has to pass back through 200 time steps, so it either fades away or blows up, and the model has trouble linking the sentiment words, which may be far from the end of the review, to the final prediction. Its test accuracy is only **76.8%**. This motivates the experiment below.

# ### Step 17: Controlled experiment (SimpleRNN vs LSTM vs GRU)
# 
# **What changes:** only the recurrent layer type. The embedding, number of units (64), max length, optimizer, learning rate, batch size, epochs and seed are all the same.
# 
# **Hypothesis:** LSTM and GRU have gates that control what the hidden state keeps and forgets, so they should learn the long 200-word dependencies much better than the SimpleRNN, giving higher and more stable validation and test accuracy.

# In[24]:


rnn_lstm, hist_lstm, pred_lstm, row_lstm = train_and_evaluate_rnn("LSTM")
plot_history({"LSTM": hist_lstm}, "LSTM - training vs validation", "rnn_curves_lstm.png")


# In[25]:


rnn_gru, hist_gru, pred_gru, row_gru = train_and_evaluate_rnn("GRU")
plot_history({"GRU": hist_gru}, "GRU - training vs validation", "rnn_curves_gru.png")


# In[26]:


# All three variants on the same axes
plot_history({"SimpleRNN": hist_simple, "LSTM": hist_lstm, "GRU": hist_gru},
             "SimpleRNN vs LSTM vs GRU - training and validation", "rnn_curves_comparison.png")


# ### Step 18: Comparing the recurrent variants

# In[27]:


rnn_rows = [row_simple, row_lstm, row_gru]
print(f"{'Model':<11}{'Params':>9}{'Time(s)':>9}{'Train acc':>11}{'Val acc':>9}{'Best ep':>9}"
      f"{'Test acc':>10}{'Precision':>11}{'Recall':>8}{'F1':>8}")
for r in rnn_rows:
    print(f"{r['model']:<11}{r['params']:>9,}{r['train_time_s']:>9}{r['final_train_acc']:>11.4f}"
          f"{r['final_val_acc']:>9.4f}{r['best_val_loss_epoch']:>9}{r['test_acc']:>10.4f}"
          f"{r['precision']:>11.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}")

# Bar chart of the test metrics for each variant
fig, ax = plt.subplots(figsize=(9, 4.5))
metrics = ["test_acc", "precision", "recall", "f1"]
for i, r in enumerate(rnn_rows):
    vals = [r[m] for m in metrics]
    bars = ax.bar(np.arange(4) + (i - 1) * 0.27, vals, 0.27, label=r["model"])
    ax.bar_label(bars, fmt="%.3f", fontsize=7)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
ax.set_ylim(0.4, 1.0); ax.set_ylabel("Score (test set)"); ax.set_title("Recurrent variants - test metrics"); ax.legend()
fig.tight_layout(); fig.savefig("outputs/rnn_metrics_comparison.png", dpi=120); plt.show()


# In[28]:


# Confusion matrix for the best recurrent model (highest test accuracy)
best_rnn = max(rnn_rows, key=lambda r: r["test_acc"])
best_pred = {"SimpleRNN": pred_simple, "LSTM": pred_lstm, "GRU": pred_gru}[best_rnn["model"]]
print("Best recurrent model:", best_rnn["model"])
plot_confusion(y_test_seq, best_pred, ["negative", "positive"],
               f"{best_rnn['model']} - confusion matrix (test set)", "rnn_confusion_best.png", rotate=False)
# The SimpleRNN's confusion matrix too, for comparison
plot_confusion(y_test_seq, pred_simple, ["negative", "positive"],
               "SimpleRNN - confusion matrix (test set)", "rnn_confusion_simplernn.png", rotate=False)


# ### RNN analysis questions
# 
# **Why is the ordering of the input sequence important?** In language, meaning depends on order. "not good, actually great" and "not great, actually good" contain the same words but mean different things. Negations ("not", "never"), intensifiers ("very") and contrasts ("but") only make sense in relation to the words around them. An RNN reads the words in order and updates its state step by step, so it can use this structure. A bag-of-words model that ignores order can't.
# 
# **What information is represented by the recurrent hidden state?** The hidden state is a 64-number vector that gets updated at every word. It acts as the network's **running summary of everything it has read so far**: which sentiment words appeared, whether a negation is active, how the review is going overall. After the last word, the final hidden state summarises the whole review, and the Dense layer uses it to make the classification.
# 
# **What limitations can a basic RNN experience when learning long-term dependencies?** During backpropagation through time, the gradient is multiplied by the recurrent weights once for every time step. Over 200 steps it usually **vanishes**, shrinking towards zero, so the words at the start of the review have almost no effect on learning. Sometimes it **explodes** instead and makes training unstable. The hidden state is also completely overwritten at every step, so information from early in the sequence fades quickly. Our SimpleRNN shows exactly these symptoms: unstable validation accuracy (a drop to 65.8% at epoch 4) and the lowest test accuracy (76.8%).
# 
# **How do LSTM or GRU units address those limitations?** They add **gates**, small learned sigmoid layers that decide what to keep, what to forget and what to output. The LSTM has a separate **cell state** that is updated mainly by addition (forget gate × old state + input gate × new information) instead of being overwritten. Because of that additive path, gradients can flow back across many time steps without vanishing. The GRU does something similar with an update gate and a reset gate and no separate cell state, so it has fewer parameters. Both can learn to hold onto an important early word, like "terrible" in the first sentence, until the end of the review.
# 
# **Which recurrent architecture was most effective, and what evidence supports it?** The **LSTM** was the most effective. It had the highest test accuracy (**86.3%** vs 81.5% for the GRU and 76.8% for the SimpleRNN), the best F1 (**0.860** vs 0.785 and 0.775) and a balanced precision/recall (0.878 / 0.843). Its validation accuracy also stayed within a narrow band (84-88%) at every epoch. The GRU result needs explaining: at its best epoch (4) it reached **87.4% validation accuracy**, the highest of any model, so the architecture itself works. But its validation loss jumped at the final epoch, and the model it ended with was biased towards predicting "negative". That gave very high precision (0.937) but low recall (0.675), with 4,066 positive reviews misclassified. So under these fixed 5-epoch settings the LSTM was the most reliable, and with **early stopping** (keeping the weights from the best validation epoch) the GRU would probably be close to the LSTM, at slightly lower cost. Both gated models learned much better than the SimpleRNN, which was the main point of the experiment. Even the LSTM's validation loss was lowest after epoch 1, though, so all three models would benefit from early stopping or dropout.

# ---
# # 3. Summary of Main Findings

# In[29]:


best_cnn = max(cnn_rows, key=lambda r: r["test_acc"])
best_rnn = max(rnn_rows, key=lambda r: r["test_acc"])

print("Best result from each part of the project\n")
print(f"{'Component':<26}{'Best model':<16}{'Test accuracy':>14}{'Macro/Binary F1':>17}{'Train time (s)':>16}")
print(f"{'Task A - CNN (Fashion-MNIST)':<26}{best_cnn['model']:<16}{best_cnn['test_acc']:>14.4f}"
      f"{best_cnn['macro_f1']:>17.4f}{best_cnn['train_time_s']:>16}")
print(f"{'Task B - RNN (IMDB)':<26}{best_rnn['model']:<16}{best_rnn['test_acc']:>14.4f}"
      f"{best_rnn['f1']:>17.4f}{best_rnn['train_time_s']:>16}")

results["summary"] = {"best_cnn": best_cnn["model"], "best_cnn_test_acc": best_cnn["test_acc"],
                      "best_cnn_macro_f1": best_cnn["macro_f1"],
                      "best_rnn": best_rnn["model"], "best_rnn_test_acc": best_rnn["test_acc"],
                      "best_rnn_f1": best_rnn["f1"]}

# Save every number from this run so the written report can use them
with open("outputs/results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nAll results saved to outputs/results.json")


# **Main findings**
# 
# 1. **CNNs suit image data.** A small two-block CNN classified Fashion-MNIST with **over 90% test accuracy**. Its filters learned edge and shape detectors, and pooling kept the model compact and tolerant to small shifts.
# 2. **Overfitting was the main problem with the baseline CNN.** Validation loss started rising after epoch 9 while training loss kept falling, with a 6.1-point train/validation gap. **Adding dropout** (the only change) removed the gap, kept validation loss falling for all 15 epochs, and raised test accuracy from **90.81% to 91.91%**, at no extra parameter cost.
# 3. **The remaining CNN errors are between visually similar classes.** Shirt, T-shirt/top, Pullover and Coat look nearly the same at 28×28 grayscale, and Shirt is the hardest class (F1 about 0.75).
# 4. **Gated recurrent units suit long text sequences.** The SimpleRNN was unstable on 200-word reviews and reached only **76.8%**. The **LSTM** was the best and most stable model (**86.3%** test accuracy, F1 0.860). The GRU reached the highest validation accuracy of all (87.4% at epoch 4), but its final epoch got worse, so its test result (81.5%) shows how much a fixed epoch count can hurt. Early stopping would be the next improvement.
# 5. **Both experiments show that the architecture has to match the data, and that training needs monitoring.** Convolution captures local spatial patterns and gated recurrence captures long-range order, but in both tasks the validation curves showed when a model started to overfit. Controlled one-variable experiments make it possible to tell exactly which change caused an improvement.
